"""One swim-to-oxygen model per condition, from the bursts of swims of paralysed larval zebrafish.

A trial = one burst of swims (a few seconds before the first swim to the end of the burst plus a post gap). For every condition the O2 change of a trial is
described by a linear filter of the swim input: O2 change(t) = gain(fish) * sum_k h(k) x(t - k)^p, with a non-positive, smooth kernel h per condition, one
exponent p for both conditions and one gain per fish, fitted by alternating least squares.

(swim_burst_model_v0.py is the earlier version of this file, with a selection of the trials by their O2 change at 20-40 s; this file has no such selection.)

Everything the notebook 03_swim_burst_oxygen_model.ipynb needs is in this file. All the fixed parameters are in figshare/parameters.json (section 'swim_burst';
the time of the swim record of every recording in 'swim_offset_s').

    1. data         swims (onset, end, swimPower1) and the O2 of every recording
    2. bursts       burst events and trials, the trials aligned to the burst onset (every burst that passes the burst rules is a trial: no selection on the O2)
    3. model        the alternating least squares fit
    4. swim-related O2 drop of every fish and condition
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from h5py import File
from scipy.linalg import toeplitz
from scipy.optimize import lsq_linear, minimize_scalar

from swim_oxygen_models import PARAMS, SAMPLE_RATE_HZ, CONDITIONS, SWIM_OFFSET_S

SR = SAMPLE_RATE_HZ
COND = list(CONDITIONS)


def _namespace(x):
    return SimpleNamespace(**{k: _namespace(v) for k, v in x.items()}) if isinstance(x, dict) else x


_B = PARAMS['swim_burst']
FISH_IDS = _B['fish']
WINDOWS = _B['windows_min']      # WINDOWS[fish][condition] = (start, stop) in minutes of the swim record
BURSTS, ALIGNED, FIT = (_namespace(_B[k]) for k in ('bursts', 'aligned', 'fit'))
GAP_FISH = _B['bursts']['gap_s_fish']      # GAP_FISH[fish][condition] = own burst gap (s)
MIN_BURST_FISH = _B['bursts']['min_burst_s_fish']      # MIN_BURST_FISH[fish] = own minimum burst length (s)
MIN_PEAK_FISH = _B['bursts']['min_swim_peak_fish']      # MIN_PEAK_FISH[fish] = own minimum swim peak (swims with a lower peak power are ignored for the bursts)


# ==================================================================================================================================
# 1. DATA
# ==================================================================================================================================
def load_recordings(root, fish_ids=FISH_IDS):
    """O2 at the native rate and the swims of every recording.

    Returns O2 (dict: fish -> O2 normalised to the mean of minutes 5-10 = 1; for a recording whose swim record starts later than its O2 record, the first
    seconds are cropped so that all the times are swim-record times) and SWIMS (DataFrame: fish, onset_s, end_s, vigor = swimPower1 of every detected swim,
    peak = the largest swim power (fltCh2 minus its baseline th2 (back2 if the file has no th2), negative values 0, divided by the 99.99th percentile of the positive values of the first 40 min)
    inside the swim)."""
    O2, rows = {}, []
    for nm in fish_ids:
        d = File(Path(root) / nm / 'data.mat', 'r')['data']
        g = lambda k: np.asarray(d[k][()]).squeeze()
        st, en, vigor = g('swimStartIndT').astype(int), g('swimEndIndT').astype(int), g('swimPower1').astype(float)
        pw = g('fltCh2') - g('th2' if 'th2' in d else 'back2'); pw[pw < 0] = 0; pw = pw / np.percentile(pw[(pw > 0) & (np.arange(len(pw)) / SR / 60 < 40)], 99.99)
        peak = np.array([pw[a:b + 1].max() if b >= a else 0.0 for a, b in zip(st, en)])      # the largest swim power of every swim
        o = np.asarray(File(Path(root) / nm / 'O2_real.mat', 'r')['O2_real'][()]).squeeze().astype(float)
        o = o / o[SR * 60 * 5:SR * 60 * 10].mean()
        O2[nm] = o[int(SWIM_OFFSET_S.get(nm, 0) * SR):]
        rows.append(pd.DataFrame(dict(fish=nm, onset_s=st / SR, end_s=en / SR, vigor=vigor, peak=peak)))
    return O2, pd.concat(rows, ignore_index=True)


# ==================================================================================================================================
# 2. BURSTS AND TRIALS
# ==================================================================================================================================
def burst_events(swims, fish_ids=FISH_IDS, windows=WINDOWS, cfg=BURSTS, gap_fish=GAP_FISH, min_burst_fish=MIN_BURST_FISH, min_peak_fish=MIN_PEAK_FISH):
    """The trials of every fish and condition: DataFrame fish, cond, t0 (trial start), on (first swim on), off (last swim off), t1 (trial end), n_swims, burst_s,
    post_s, pre_gap_s, next_gap_s (times in s of the swim record).

    Swims with a peak power below the minimum of the fish (cfg.min_swim_peak, or min_peak_fish[fish]) are ignored. Bursts = runs of swims less than cfg.gap_s
    apart (end of a swim to the onset of the next). A burst becomes a trial if its length (at least cfg.min_burst_s, or min_burst_fish[fish]; at most
    cfg.max_burst_s) and number of swims are within the limits, the whole trial lies inside the window of the condition and its first swim starts at least
    cfg.min_onset_sep_s after the first swim of the previous kept trial. Fish and conditions in gap_fish use their own gap and keep only trials whose first swims
    are at least cfg.no_overlap_s apart."""
    max_burst = np.inf if cfg.max_burst_s is None else cfg.max_burst_s
    rows = []
    for nm in fish_ids:
        s = swims[swims.fish == nm]; s = s[s.peak >= min_peak_fish.get(nm, cfg.min_swim_peak)]; s0, e0 = s.onset_s.values, s.end_s.values      # the weak swims are ignored
        min_burst = min_burst_fish.get(nm, cfg.min_burst_s)
        for c in COND:
            lo, hi = [x * 60 for x in windows[nm][c]]
            own = gap_fish.get(nm, {}).get(c); gap_c = cfg.gap_s if own is None else own
            st = np.flatnonzero(np.r_[True, (s0[1:] - e0[:-1]) >= gap_c]); en = np.r_[st[1:] - 1, len(s0) - 1]      # first and last swim of every burst
            on, off = s0[st], e0[en]; nxt = np.r_[on[1:], np.inf]; prev = np.r_[-np.inf, off[:-1]]
            last_on = last_kept = -np.inf
            for k in range(len(on)):
                if not (min_burst <= off[k] - on[k] <= max_burst): continue
                if en[k] - st[k] + 1 < cfg.min_burst_swims: continue
                t0 = on[k] - cfg.pre_s; t1 = off[k] + min(cfg.post_max_s, nxt[k] - off[k])      # the trial: from pre_s before the first swim to the end of the post gap
                if t0 < lo or t1 > hi: continue      # the whole trial inside the window of the condition
                if own is not None and on[k] < last_on + cfg.no_overlap_s: continue      # keep a few, non-overlapping trials
                if on[k] < last_kept + cfg.min_onset_sep_s: continue      # a repeat: inside the first seconds of the previous kept trial
                last_kept = last_on = on[k]
                rows.append(dict(fish=nm, cond=c, t0=t0, on=on[k], off=off[k], t1=t1, n_swims=int(en[k] - st[k] + 1), burst_s=off[k] - on[k], post_s=t1 - off[k],
                                 pre_gap_s=on[k] - prev[k], next_gap_s=nxt[k] - off[k]))
    return pd.DataFrame(rows)


def align_bursts(o2, evt, fish_ids=FISH_IDS, windows=WINDOWS, cfg=ALIGNED):
    """The O2 of every trial on one time axis around the burst onset (cfg.pre_s before to cfg.post_s after), as flat arrays, one row per burst, ordered by
    condition, then fish.

    Returns a dict: oxygen (n bursts x n time bins, O2 change in % relative to the mean O2 in cfg.baseline_s), epoch (0 normoxia, 1 hypoxia), animal (index in
    fish_ids), onset (s), burst_s, n_swims, time (s from the burst onset, bin centres). A burst whose piece reaches outside the window is left out; no other
    selection is made (the trials are the bursts of burst_events)."""
    nb = int(round(cfg.bin_s * SR)); n = int((cfg.pre_s + cfg.post_s) / cfg.bin_s); time = (np.arange(n) + 0.5) * cfg.bin_s - cfg.pre_s
    AL = {c: [] for c in COND}
    for nm in fish_ids:
        cO = np.r_[0.0, np.cumsum(o2[nm])]
        for _, e in evt[evt.fish == nm].iterrows():
            lo, hi = [x * 60 for x in windows[nm][e.cond]]
            if e.on - cfg.pre_s < lo or e.on + cfg.post_s > hi: continue      # the whole piece inside the window of the condition
            idx = int(round((e.on - cfg.pre_s) * SR)) + nb * np.arange(n + 1)
            o = (cO[idx[1:]] - cO[idx[:-1]]) / nb
            b0, b1 = [int(round((e.on + b) * SR)) for b in cfg.baseline_s]
            AL[e.cond].append(dict(animal=fish_ids.index(nm), on=e.on, n_swims=e.n_swims, burst_s=e.burst_s, o=100 * (o - (cO[b1] - cO[b0]) / (b1 - b0))))
    allb = [(ci, t) for ci, c in enumerate(COND) for t in AL[c]]
    al = dict(oxygen=np.array([t['o'] for ci, t in allb]), epoch=np.array([ci for ci, t in allb]), animal=np.array([t['animal'] for ci, t in allb]),
              onset=np.array([t['on'] for ci, t in allb]), burst_s=np.array([t['burst_s'] for ci, t in allb]), n_swims=np.array([t['n_swims'] for ci, t in allb]), time=time)
    return al


def per_second(al, swims, fish_ids=FISH_IDS, cfg=ALIGNED):
    """The aligned bursts in bins of 1 s: oxygen_1s (O2 change, %), swim_1s (swim input: sum of sqrt(swimPower1) of the swims that start in the second, minus the
    cfg.swim_baseline_percentile of the seconds before the onset, not below 0) and time_1s (s from the onset)."""
    ds = int(round(1.0 / cfg.bin_s)); n = al['oxygen'].shape[1] // ds
    oxygen_1s = al['oxygen'][:, :n * ds].reshape(len(al['oxygen']), n, ds).mean(2)
    time_1s = al['time'][:n * ds].reshape(n, ds).mean(1)
    edges = np.arange(-cfg.pre_s, cfg.post_s + 0.5, 1.0); swim_1s = np.zeros((len(al['onset']), len(edges) - 1))
    by_fish = {nm: (g.onset_s.values, np.sqrt(g.vigor.clip(lower=0).values)) for nm, g in swims.groupby('fish')}
    for i, (a, on) in enumerate(zip(al['animal'], al['onset'])):
        t, v = by_fish[fish_ids[a]]; swim_1s[i] = np.histogram(t - on, bins=edges, weights=v)[0]
    swim_1s = swim_1s - np.percentile(swim_1s[:, :int(cfg.pre_s)], cfg.swim_baseline_percentile, axis=1, keepdims=True)
    swim_1s[swim_1s < 0] = 0
    return oxygen_1s, swim_1s, time_1s


# ==================================================================================================================================
# 3. THE MODEL
# ==================================================================================================================================
def r2(y, q):
    return 1 - ((y - q) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def fit_model(X, Y, time_1s, epoch, animal, cfg=FIT, oxygen_scale=1 / 100):
    """Alternating least squares of  Y_i(t) = g_a(i) * sum_{k=1}^{L} h_c(i)(k) * X_i(t - k)^p  on all the given trials (X: swim input, Y: O2 change in %,
    n trials x n seconds, 1 s bins; the fit uses Y * oxygen_scale, i.e. the change as a fraction by default).

    Per condition c a kernel h_c (L = cfg.lag_s lags, every weight <= 0 if cfg.nonpos else free sign, smoothness penalty cfg.smooth on its second difference, relative to the data term, zeros
    before the first and after the last lag); one gain per fish for both conditions (mean gain over all the trials = 1, the scale goes to the kernels); one exponent
    p for both conditions (grid cfg.p_grid, then a 1-D refinement around the best value). Steps at a given p: (1) the kernel of each condition = bounded least
    squares for the current gains, (2) the gains = least squares (>= 0) for the current kernels, until the SSE stops changing. Seconds from cfg.fit_start_s
    (excluded) to cfg.fit_end_s are fitted.

    Returns a dict: p, lags, time (the fitted seconds), n_fit, kernels / gains / R2 per condition in RES[condition] (use = trial indices, h, g, P = prediction,
    an = fish index of every trial), R2 over both conditions, gain of every fish."""
    Y = Y * oxygen_scale
    L = int(cfg.lag_s); lags = np.arange(1, L + 1)
    end = np.inf if cfg.fit_end_s is None else cfg.fit_end_s
    fit_bins = (time_1s > cfg.fit_start_s) & (time_1s <= end); n_fit = int(fit_bins.sum())
    nc = len(COND); trials = [np.flatnonzero(epoch == j) for j in range(nc)]
    lagged = lambda x: toeplitz(x, np.r_[x[0], np.zeros(L)])[fit_bins][:, 1:]      # column k = x(t - k) at the fitted seconds t (n_fit x L)
    design = lambda Xs, p: np.vstack([lagged(x ** p) for x in Xs])      # the lagged x^p of all the trials (n trials * n_fit x L), once for a p
    predict = lambda D, h: (D @ h).reshape(-1, n_fit)
    E = np.vstack([np.zeros((2, L)), np.eye(L), np.zeros((2, L))]); PD = np.diff(E, 2, axis=0)      # second difference of the zero-padded kernel

    def gains_for(P, Yf, an):      # gain of every fish (least squares, >= 0) for the predictions P (gain 1)
        g = np.ones(len(P))
        for k in np.unique(an):
            m = np.flatnonzero(an == k); pf = P[m].ravel(); g[m] = max(0.0, pf @ Yf[m].ravel() / max(pf @ pf, 1e-30))
        return g

    def fit_h(D, Yf, g_rows, sc):      # kernel of one condition: min ||y - g D h||^2 + smooth * sc * ||PD h||^2 (h <= 0 if cfg.nonpos)
        A = np.vstack([D * g_rows[:, None], np.sqrt(cfg.smooth * sc) * PD]); b = np.r_[Yf.ravel(), np.zeros(len(PD))]
        return lsq_linear(A, b, bounds=(-np.inf, 0.0 if cfg.nonpos else np.inf), method='bvls', max_iter=500).x

    def fit_p(p, init=None):
        Ds = [design(X[u], p) for u in trials]; Yfs = [Y[u][:, fit_bins] for u in trials]; ans = [animal[u] for u in trials]
        scs = [np.trace(D.T @ D) / L for D in Ds]; an = np.concatenate(ans); Yc = np.vstack(Yfs)
        g = np.ones(len(an)); H = [np.zeros(L) for _ in range(nc)] if init is None else [h.copy() for h in init]; sse_old = np.inf
        for it in range(cfg.als_iters):
            k0 = 0
            for j in range(nc):
                n = len(trials[j]); H[j] = fit_h(Ds[j], Yfs[j], np.repeat(g[k0:k0 + n], n_fit), scs[j]); k0 += n
            P = np.vstack([predict(Ds[j], H[j]) for j in range(nc)]); g = gains_for(P, Yc, an)
            s = g.mean()
            if s > 0: g = g / s; H = [h * s for h in H]      # mean gain over all the trials = 1: the scale goes to the kernels
            sse = ((Yc - g[:, None] * np.vstack([predict(Ds[j], H[j]) for j in range(nc)])) ** 2).sum()
            if abs(sse_old - sse) <= cfg.als_tol * sse: break
            sse_old = sse
        return dict(sse=sse, H=H, g=g, an=an, Yc=Yc, Ds=Ds, iters=it + 1)

    p_grid = list(cfg.p_grid); grid = {p0: fit_p(p0) for p0 in p_grid}
    pb = min(grid, key=lambda q: grid[q]['sse']); i = p_grid.index(pb); lo, hi = p_grid[max(i - 1, 0)], p_grid[min(i + 1, len(p_grid) - 1)]
    r = minimize_scalar(lambda q: fit_p(q, grid[pb]['H'])['sse'], bounds=(lo, hi), method='bounded', options=dict(xatol=1e-2)); p_best = float(r.x); best = fit_p(p_best, grid[pb]['H'])
    if best['sse'] > grid[pb]['sse']: p_best, best = pb, grid[pb]

    RES, k0 = {}, 0
    for j, name in enumerate(COND):
        u = trials[j]; n = len(u); g = best['g'][k0:k0 + n]; P = g[:, None] * predict(best['Ds'][j], best['H'][j]); k0 += n
        RES[name] = dict(use=u, h=best['H'][j], g=g, P=P, an=animal[u], r2=r2(Y[u][:, fit_bins].ravel(), P.ravel()))
    yall = np.concatenate([Y[RES[c]['use']][:, fit_bins].ravel() for c in COND]); pall = np.concatenate([RES[c]['P'].ravel() for c in COND])
    return dict(p=p_best, sse=best['sse'], lags=lags, fit_bins=fit_bins, RES=RES, r2=r2(yall, pall), gain={a: best['g'][best['an'] == a][0] for a in np.unique(best['an'])})


# ==================================================================================================================================
# 4. SWIM-RELATED O2 DROP
# ==================================================================================================================================
def swim_related_o2_drop(fit, swims, fish_ids=FISH_IDS, windows=WINDOWS):
    """For every fish and condition, over all the swims of its window: S = gain * sum_swims sqrt(swimPower1)^p * peak, with peak = the largest O2 drop of the
    kernel of the condition (%, per unit of the swim input); S is in % (a sum of per-swim peak drops) and S / T (T = window length in s) is in %/s: the gross O2 drop that the swims generate per second of the window
    (positive = the swims lower the O2; not a net change of the level, the recovery is not counted). Also the number of swims, the mean swim input, the swim frequency and the swim input per second (sum of the swim inputs / T) of the window. A fish without a trial in a condition has NaN gain."""
    rows = []
    for a, nm in enumerate(fish_ids):
        s = swims[swims.fish == nm]
        for c in COND:
            f = fit['RES'][c]; m = f['an'] == a
            lo, hi = [t * 60 for t in windows[nm][c]]; w = np.sqrt(s[(s.onset_s >= lo) & (s.onset_s < hi)].vigor.clip(lower=0).values); T = hi - lo
            gain = f['g'][m][0] if m.any() else np.nan
            peak = -100 * f['h'].min()
            S = gain * (w ** fit['p']).sum() * peak
            rows.append(dict(fish=nm, cond=c, minutes=T / 60, n_swims=len(w), mean_vigor=w.mean(), swims_per_sec=len(w) / T, vigor_per_s=w.sum() / T, gain=gain, peak_drop_pct=peak, S_pct=S, O2_drop_pct_per_s=S / T))
    return pd.DataFrame(rows)

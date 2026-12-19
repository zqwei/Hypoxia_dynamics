"""Plot helpers of the notebooks."""
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import wilcoxon

import swim_oxygen_models as som


def model_comparison_panel(ax, RES, col_n, col_h, models, conditions, colors, relative_to=None):
    """One group per model, normoxia and hypoxia side by side: bar = mean over the fish, error bar = SEM, dots = fish.
    col_n, col_h: columns of RES (one row per fish and model) for the two conditions; relative_to: a model whose value (same fish) is subtracted."""
    xs, w = np.arange(len(models)), 0.4
    L = []
    for c, col in zip(conditions, (col_n, col_h)):
        for m in models:
            v = RES[RES.model == m].set_index('fish')[col]
            if relative_to is not None: v = v - RES[RES.model == relative_to].set_index('fish')[col]
            L += [{'model': m, 'condition': c, 'fish': f, 'value': x} for f, x in v.items()]
    L = pd.DataFrame(L)
    for ci, c in enumerate(conditions):
        d = L[L.condition == c].groupby('model').value.agg(['mean', 'sem']).loc[models]; x = xs + (ci - 0.5) * w
        ax.bar(x, d['mean'], w * 0.8, edgecolor=colors[c], color='none', linewidth=2, label=c)
        ax.errorbar(x, d['mean'], d['sem'], fmt='none', ecolor=colors[c], capsize=0, elinewidth=2)
    sns.swarmplot(data=L, x='model', y='value', hue='condition', order=models, hue_order=list(conditions), palette=colors, dodge=True, size=4, alpha=1, legend=False, ax=ax)


def paired_bar(ax, SWR, col, ylabel, fish_ids, conditions, colors):
    """Bar = mean over the fish, error bar = SEM, thin line = one fish (first -> second condition); title = paired Wilcoxon p over the fish with both."""
    P = SWR.pivot(index='fish', columns='cond', values=col).reindex(fish_ids)[list(conditions)]
    for fish in fish_ids: ax.plot([0, 1], P.loc[fish].values, '-k', lw=1)
    for j in range(2):
        v = P[conditions[j]].dropna().values
        ax.bar(j, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color=colors[j], capsize=0, width=0.6, zorder=0)
    both = P.dropna(); txt = f'Wilcoxon p = {wilcoxon(both[conditions[0]], both[conditions[1]]).pvalue:.3f}' if len(both) >= 3 else ''
    ax.set_xticks([0, 1]); ax.set_xticklabels(conditions); ax.set_ylabel(ylabel); ax.set_title(txt, fontsize=8); ax.axhline(0, color='k', lw=0.3)


def kernels(LFULL, i, kind):
    """Kernel of each condition of the Full model of fish i: {condition: weights} (swim lags 1..n_lags, O2 lags 0..n_lags-1)."""
    f = LFULL[i][som.FULL_MODEL]; ks = [som.kernels_of(f['w'], f['blocks'], ci) for ci in (0, 1)]
    return {c: ks[ci][1] if kind == 'swim' else ks[ci][2] for ci, c in enumerate(som.CONDITIONS)}


def kernel_scale(LFULL, i, kind):
    """Largest |weight| of one kernel ('swim' or 'o2') of fish i over both conditions."""
    return max(np.abs(w).max() for w in kernels(LFULL, i, kind).values()) or 1.0


def intercepts(LFULL, i):
    """Fitted intercepts (normoxia, hypoxia) of the Full model of fish i."""
    f = LFULL[i][som.FULL_MODEL]; blk = [b for b in f['blocks'] if b[0] == 'icpt'][0]
    return f['w'][blk[1]:blk[1] + blk[2]]


def ols(x, y):
    """Slope and intercept of y on x (all the points)."""
    return np.polyfit(x.ravel(), y.ravel(), 1)


def mean_matrices(SIM, ci, k):
    """Transition matrices P(state(t+k) | state(t)) of the data and of every model in condition ci, averaged over the fish with >= 20 real pairs for both
    states at this lag: ({'data' or model label: 2 x 2 matrix}, number of fish)."""
    err, use = som.transition_errors(SIM, ci, k)
    out = {'data': np.mean([som.transition_matrix(SIM[i]['real'], ci, k) for i in use], axis=0)}
    for m in som.MODEL_NAMES: out[som.LABELS[m]] = np.mean([som.transition_matrix(SIM[i]['model'][m], ci, k) for i in use], axis=0)
    return out, len(use)


def f_curve(ax, p, xmax):
    """The f function of the burst model, f(x) = x^p (one exponent for both conditions), against the swim input x = sqrt(swimPower1)."""
    x = np.linspace(0, xmax, 200)
    ax.plot(x, x ** p, 'k', lw=2)
    ax.set_xlabel('swim input x')
    ax.set_ylabel('f(x)')
    ax.set_title(f'f(x) = x^{p:.2f}', fontsize=8)
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=-0.03, right=xmax)


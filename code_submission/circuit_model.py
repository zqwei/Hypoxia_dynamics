"""
Circuit model of swimming: 
a CPG input drives swim events, 
swims drive NEMO, 
NEMO releases NE, 
NE drives the astroglia, 
and NE and the astroglia act back on the swim probability.
"""
import numpy as np

DT = 0.01      # time step (s)
T_TOTAL_S = 600      # simulated time (s)


def simulate(k_nemo, 
             t_total_s=T_TOTAL_S, 
             dt=DT, 
             tau_swim=0.05, 
             tau_nemo=0.1, 
             tau_glia=3, 
             tau_ne=0.1, 
             g_glia = 3,
             seed=None):
    """
    One simulation; 
    k_nemo = the NEMO increase per swim; 
    g_glia = the gain of NE signaling to the astroglia.
    The CPG gives an input every second.
    Returns bouts(swim trace): (bout start steps, bout end steps, bouts per second, mean bout duration in s).
    """
    prng = np.random.RandomState(seed)
    t_tot = int(t_total_s / dt)
    cpg_swim = np.zeros(t_tot)
    cpg_swim[int(1 / dt)::int(1 / dt)] = 1
    swim_prob = prng.rand(t_tot)
    swim_prob_exp = ne = glia = nemo = swim = ref = 0
    swim_ = np.zeros(t_tot)
    for t in range(t_tot):
        swim_prob_exp = -swim_prob_exp / tau_swim * dt + swim_prob_exp + cpg_swim[t]
        swim_prob_exp = max(swim_prob_exp + np.clip(ne - glia, -3, 3) / 3, 0)
        swim_prob_exp = min(swim_prob_exp, 1)
        swim = 1 if (swim_prob[t] < swim_prob_exp) and (swim_prob_exp > 0.01) and (swim == 0) and (t >= ref) else 0
        if swim: ref = t + 1 - 0.015 / dt * np.log(1 - prng.rand())
        nemo = (-nemo + swim * k_nemo) / tau_nemo * dt + nemo
        ne = max((-ne + max(nemo - 0.3, 0)*10) / tau_ne * dt + ne, 0)
        glia = max((-glia + ne * g_glia) / tau_glia * dt + glia, 0)
        swim_[t] = swim
    return bouts(swim_, dt)

def bouts(swim, dt=DT, max_gap=0.05):
    """
    Bouts from a swim trace (swims no more than max_gap apart belong to one bout):
    (start steps, end steps, bouts per second, mean bout duration in s).
    """
    t = np.where(swim)[0]
    new = np.diff(t) > int(round(max_gap / dt))
    start, end = t[np.r_[True, new]], t[np.r_[new, True]]
    return start, end, len(start) / (len(swim) * dt), np.mean(end - start + 1) * dt


def swim_rate(bouts, t_total_s=T_TOTAL_S):
    """Swim bouts per second of the simulated time."""
    return bouts[2]

"""Wrong-history placebo with the current term and historical gradient weights fixed."""
import numpy as np


def history_shift(current, inverses, gradient_at, beta, shift):
    n = len(inverses)
    if n < 2 or shift % n == 0:
        raise ValueError("history must permit a derangement")
    direction = current.clone()
    for j in range(n):
        direction.addmm_(gradient_at(j), inverses[(j+shift) % n], alpha=beta**(n-j))
    return direction


def contrasts(arms, paired, current, joint):
    adjusted = {}
    for name, arm in arms.items():
        obs = np.array(arm['observations'])
        adjusted[name] = obs[:,0] - (obs[:,1]-obs[:,1].mean())*obs[:,2].mean()/obs[:,3].mean()
    adjusted['mean_shuffle'] = (adjusted['shift_plus']+adjusted['shift_minus'])/2
    draws = np.random.default_rng(42).integers(len(adjusted[paired]),size=(10000,len(adjusted[paired])))
    result = {}
    for ref in ('mean_shuffle',current,joint):
        delta = adjusted[paired]-adjusted[ref]
        result[ref] = [delta.mean(),*np.quantile(delta[draws].mean(1),[.025,.975])]
    return result

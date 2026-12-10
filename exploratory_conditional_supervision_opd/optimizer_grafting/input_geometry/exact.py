"""Verify the interpolated comparison with direct full-vocabulary KL matching."""
import numpy as np
import torch


def matched_scores(cache, target, initial, objective):
    """Choose a scalar by unlabeled output drift. Teacher feedback only scores it."""
    scale=initial
    for _ in range(8):
        scores=[]
        derivatives=[]
        for lp,change,ix,adv in cache:
            delta=change.double()
            q=lp+scale*delta
            logz=q.logsumexp(-1)
            p_mean=(lp.exp()*delta).sum(-1)
            kl=(logz-scale*p_mean).mean().item()
            deriv=((q-logz[:,None]).exp()*delta).sum(-1)-p_mean
            shift=scale*delta.gather(1,ix)-logz[:,None]
            scores.append([(objective(shift,adv)-adv).sum(1).mean().item(),kl])
            derivatives.append(deriv.mean().item())
        error=np.mean([row[1] for row in scores])-target
        if abs(error)<=max(1e-13,1e-6*target):
            return dict(scale=float(scale),gain_kl=scores)
        slope=np.mean(derivatives)
        assert slope>0
        scale=float(np.clip(scale-error/slope,scale*.5,scale*2))
    raise RuntimeError('failed to match mean policy KL')

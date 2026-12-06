"""Student completion and Horvitz-Thompson estimators on native Top-16 advantages."""
import math
import numpy as np
import torch


def sample_rows(rows, seed):
    rng = np.random.default_rng(seed)
    ranks = np.broadcast_to(np.arange(2,16,dtype=np.int64), (rows,14))
    return torch.from_numpy(rng.permuted(ranks,axis=1)[:,:2].copy())


@torch.no_grad()
def log_remaining(anchor_lp, scorer_complement):
    log_mass = anchor_lp.double().logsumexp(-1)
    stable = log_mass <= -1e-4
    result = scorer_complement.double().clone()
    x = log_mass[stable]
    result[stable] = torch.where(x < -math.log(2), torch.log1p(-x.exp()), (-torch.expm1(x)).log())
    assert result.isfinite().all()
    return result, ~stable


@torch.no_grad()
def estimate(anchor_adv, observed_adv, sampled, weights, log_ratio, residual):
    n,k = sampled.shape
    assert sampled.min() >= 2 and sampled.max() < 16
    if k == 14:
        return torch.zeros_like(weights).scatter(1,sampled,observed_adv).index_copy(
            1,torch.arange(2,device=weights.device),anchor_adv)
    base = weights.double()*log_ratio[:,None] if residual else torch.zeros_like(weights,dtype=torch.float64)
    selected = base.gather(1,sampled)
    output = base.scatter(1,sampled,selected+(14/k)*(observed_adv.double()-selected))
    output[:,:2] = anchor_adv
    assert output.isfinite().all()
    return output.to(weights.dtype)

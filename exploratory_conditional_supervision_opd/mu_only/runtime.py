import json
from pathlib import Path

import torch


@torch.no_grad()
def apply(batch, original, step, arm, directory):
    valid = batch.batch['response_mask'].bool()
    reference = original[valid].double()
    weights = batch.batch['student_top_k_log_probs'][valid].double().softmax(-1)
    mu = reference.sum(-1, keepdim=True)
    target = torch.zeros_like(original)
    target[valid] = (mu * weights).to(original)
    observed = target[valid].double()
    torch.testing.assert_close(observed.sum(-1, keepdim=True), mu, rtol=2e-6, atol=2e-6)
    relative = observed - weights * observed.sum(-1, keepdim=True)
    torch.testing.assert_close(relative, torch.zeros_like(relative), rtol=0, atol=2e-6)
    assert target.isfinite().all()
    metrics = dict(step=step, positions=len(reference), mu_mean=mu.mean().item(),
                   retained_advantage_energy=observed.square().sum().item(),
                   removed_relative_energy=(reference-mu*weights).square().sum().item(),
                   max_relative_leak=relative.abs().max().item())
    with (Path(directory)/'feedback.jsonl').open('a') as f:
        print(json.dumps(metrics, allow_nan=False),file=f)
    return target

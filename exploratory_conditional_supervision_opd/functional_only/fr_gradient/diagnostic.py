import json
from pathlib import Path

import torch
import torch.distributed as dist

from functional import components
from historical import attach
from measure import before, logits


def drive(worker, batch, directory):
    valid = batch.batch['response_mask'].bool()
    original = batch.batch['advantages']
    head = original[valid]
    mass, entropy, _ = components(batch.batch['student_top_k_log_probs'][valid], head)
    for label in ('A', 'F', 'R'):
        if label == 'A':
            adv = original
        else:
            adv = torch.zeros_like(original)
            signal = mass + entropy if label == 'F' else head.double() - entropy
            adv[valid] = signal.to(original)
        batch.meta_info['once_arm'] = label
        batch.batch['advantages'] = adv
        output = worker.update_actor(batch)
    return output


@torch.no_grad()
def finish(actor, label, directory):
    assert actor.once_score_diff == 0
    layout = actor.once_layout.hexdigest()
    if label == 'A':
        actor.reference_layout = layout
    assert layout == actor.reference_layout
    params = [p.grad.detach() for p in actor.once_params if p.numel()]
    refs = actor.once_refs
    labels = list(refs)
    sums = torch.zeros(1 + 2 * len(labels), device='cuda', dtype=torch.float64)
    for i, grad in enumerate(params):
        for offset in range(0, grad.numel(), 262144):
            sl = slice(offset, offset + 262144)
            current = grad.reshape(-1)[sl].double()
            sums[0] += current.dot(current)
            for j, name in enumerate(labels):
                prev = refs[name][i].reshape(-1)[sl].to(current)
                sums[1+2*j] += current.dot(prev)
                diff = current - prev
                sums[2+2*j] += diff.dot(diff)
    dist.all_reduce(sums)
    assert sums.isfinite().all()
    if label != 'R':
        refs[label] = [g.to('cpu', copy=True) for g in params]
    if dist.get_rank() == 0:
        row = dict(label=label, norm2=sums[0].item(), pairs={
            name:dict(dot=sums[1+2*j].item(), distance2=sums[2+2*j].item())
            for j,name in enumerate(labels)})
        with Path(directory, 'pairs.jsonl').open('a') as f:
            print(json.dumps(row, allow_nan=False), file=f)
    actor.selfrl_move = 0.
    return sums[0].sqrt().float()

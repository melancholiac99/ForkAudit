import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist

SEEDS = range(20261210, 20261218)


def drive(worker, batch, directory):
    run = Path(directory)
    recorded = json.loads((run.parent / 'one-step-aceg/batch.json').read_text())
    assert json.loads((run / 'batch.json').read_text()) == recorded
    c = batch.batch['once_C']
    signals = {'C': c, 'G-C': batch.batch['once_G'] - c, 'E-C': batch.batch['once_E'] - c}
    valid = batch.batch['response_mask'].bool()
    for seed in [None, *SEEDS]:
        signs = torch.ones_like(valid, dtype=c.dtype)
        if seed is not None:
            generator = torch.Generator().manual_seed(seed)
            draws = torch.randint(2, (int(valid.sum()),), generator=generator)
            signs[valid] = (2 * draws - 1).to(signs)
        for name, signal in signals.items():
            batch.batch['advantages'] = signal * signs.unsqueeze(-1)
            batch.meta_info['once_arm'] = f'{name}:{seed}'
            output = worker.update_actor(batch)
    return output


def before(actor):
    assert not actor.actor_optimizer.state
    if not hasattr(actor, 'common_rng'):
        actor.common_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    torch.set_rng_state(actor.common_rng[0])
    torch.cuda.set_rng_state(actor.common_rng[1])
    actor.layout = hashlib.sha256()


def layout(actor, inputs, head):
    mask = inputs['response_mask'].bool()
    assert torch.equal(head.detach()[mask], inputs['student_top_k_log_probs'][mask])
    for value in (inputs['input_ids'], mask):
        actor.layout.update(value.detach().contiguous().cpu().numpy().tobytes())


@torch.no_grad()
def finish(actor, label, directory):
    layout_hash = actor.layout.hexdigest()
    if not hasattr(actor, 'common_layout'):
        actor.common_layout = layout_hash
    assert layout_hash == actor.common_layout
    square = torch.zeros((), device='cuda', dtype=torch.float64)
    for group in actor.actor_optimizer.param_groups:
        for p in group['params']:
            if p.requires_grad and p.numel():
                assert p.grad is not None
                for chunk in p.grad.reshape(-1).split(262144):
                    value = chunk.double()
                    square += value.dot(value)
    dist.all_reduce(square)
    assert torch.isfinite(square) and square > 0
    if dist.get_rank() == 0:
        with (Path(directory) / 'energy.jsonl').open('a') as f:
            print(json.dumps(dict(label=label, squared_norm=square.item())), file=f)
    actor.selfrl_move = 0.
    return square.sqrt()

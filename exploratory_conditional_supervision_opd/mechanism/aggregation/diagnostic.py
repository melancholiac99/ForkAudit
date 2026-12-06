import hashlib
import json
import statistics
import math
from pathlib import Path

import torch
import torch.distributed as dist

SEEDS = range(20261210, 20261218)


def drive(worker, batch, directory):
    run = Path(directory)
    initial = run.name == 'base'
    if initial:
        expected = json.loads((run.parent.parent / 'one-step-aceg/batch.json').read_text())
        assert json.loads((run / 'batch.json').read_text()) == expected
    a = batch.batch['advantages']
    c = batch.batch['once_C']
    signals = {'A': a, 'C': c, 'C-A': c-a,
               'G-C': batch.batch['once_G']-c, 'E-C': batch.batch['once_E']-c}
    valid = batch.batch['response_mask'].bool()
    assert valid.shape[0] == 64 and valid.any(dim=1).all()
    def measure(kind, seed, names):
        generator = torch.Generator().manual_seed(seed)
        signs = torch.ones_like(valid, dtype=c.dtype)
        if kind == 'token':
            draws = torch.randint(2, (int(valid.sum()),), generator=generator)
            signs[valid] = (2*draws-1).to(signs)
        if kind == 'traj':
            draws = torch.randint(2, (len(valid), 1), generator=generator)
            signs = (2*draws-1).to(signs) * valid
            assert ((signs == (2*draws-1).to(signs)) | ~valid).all()
        for name in names:
            batch.batch['advantages'] = signals[name] * signs.unsqueeze(-1)
            batch.meta_info['once_arm'] = f'{kind}:{seed}:{name}'
            output = worker.update_actor(batch)
        return output
    output = measure('full', 0, ['C-A'] if initial else signals)
    if initial:
        row = json.loads((run/'energy.jsonl').read_text().splitlines()[0])
        reference = json.loads((run/'one_step.json').read_text())['raw']
        gram = {r['arm']: r['gram']['gradient'] for r in reference}
        expected = gram['A']['A'] + gram['C']['C'] - 2*gram['C']['A']
        assert abs(row['squared_norm']/expected-1) < .02
    for seed in SEEDS:
        output = measure('token', seed, ['A','C-A'] if initial else signals)
    for seed in range(20261310, 20261318):
        output = measure('traj', seed, signals)
    rows = [json.loads(line) for line in (run/'energy.jsonl').read_text().splitlines()]
    for name in signals:
        vals = [r['squared_norm'] for r in rows if r['label'].startswith('traj:') and r['label'].endswith(':'+name)]
        assert len(vals) == 8
        if statistics.stdev(vals)/math.sqrt(8) > .10*statistics.mean(vals):
            for seed in range(20261318, 20261326):
                output = measure('traj', seed, signals)
            break
    return output


def before(actor):
    assert not actor.actor_optimizer.state
    if not hasattr(actor, 'common_rng'):
        actor.common_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    torch.set_rng_state(actor.common_rng[0])
    torch.cuda.set_rng_state(actor.common_rng[1])
    actor.logit_sq = torch.zeros((), device="cuda", dtype=torch.float64)
    actor.layout = hashlib.sha256()


def layout(actor, inputs, head, loss, label):
    mask = inputs['response_mask'].bool()
    assert torch.equal(head.detach()[mask], inputs['student_top_k_log_probs'][mask])
    if label.startswith('full:'):
        coeff = torch.autograd.grad(loss, head, retain_graph=True)[0][mask].detach().double()/dist.get_world_size()
        mu = coeff.sum(-1, keepdim=True)
        h = coeff-head.detach()[mask].double().exp()*mu
        tail = inputs['once_tail'][mask].double()*mu.squeeze(-1)
        actor.logit_sq += h.square().sum()+tail.square().sum()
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
    dist.all_reduce(actor.logit_sq)
    peak = torch.tensor(torch.cuda.max_memory_allocated(), device='cuda')
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    if dist.get_rank() == 0:
        with (Path(directory) / 'energy.jsonl').open('a') as f:
            print(json.dumps(dict(label=label, squared_norm=square.item(), logit_sq=actor.logit_sq.item() if label.startswith('full:') else None, peak_bytes=peak.item())), file=f)
    actor.selfrl_move = 0.
    return square.sqrt()

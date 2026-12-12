"""Validate the resumable state of the saved Momentum checkpoints."""

import argparse
from itertools import islice
import json
import math
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
STEPS = (10, 25, 50)


def optimizer_receipts(train, last_step):
    with (train / 'optimizer.jsonl').open() as log:
        rows = [json.loads(line) for line in islice(log, last_step)]
        if last_step == 50:
            assert not log.read().strip(), 'Unexpected updates after step 50'
    assert [row['step'] for row in rows] == list(range(1, last_step + 1))
    alpha = rows[0]['alpha']
    assert math.isfinite(alpha) and alpha > 0
    assert all(row['alpha'] == alpha and row['beta'] == .9 and row['arm'] == 'momentum'
               and math.isfinite(row['update_norm']) and row['update_norm'] > 0 for row in rows)
    assert math.isclose(rows[0]['update_norm'], rows[0]['first_adam_adaptive_norm'], rel_tol=.002)
    return alpha


def verify_step(checkpoint, step, alpha):
    dataloader = torch.load(checkpoint / 'data.pt', map_location='cpu', weights_only=False)
    assert dataloader['_snapshot']['_snapshot_step'] + dataloader['_steps_since_snapshot'] == step
    actor = checkpoint / 'actor'
    records = []
    for rank in range(4):
        model = actor / f'model_world_size_4_rank_{rank}.pt'
        assert model.stat().st_size > 0
        extra = torch.load(actor / f'extra_state_world_size_4_rank_{rank}.pt',
                           map_location='cpu', weights_only=False)
        assert extra['lr_scheduler']['last_epoch'] == step
        rng = extra['rng']
        assert {'cpu', 'numpy', 'random', 'cuda'} <= rng.keys()
        assert rng['cpu'].numel() and rng['cuda'].numel()
        path = actor / f'optim_world_size_4_rank_{rank}.pt'
        state = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
        group, = state['param_groups']
        assert group['opd_fixed_momentum_alpha'] == alpha
        assert set(state['state']) == set(group['params'])
        for slot in state['state'].values():
            assert set(slot) == {'step', 'exp_avg'} and int(slot['step']) == step
            assert slot['exp_avg'].dtype == torch.float32
        records.append({'rank': rank, 'local_flat_groups': len(group['params']),
                        'optimizer_bytes': path.stat().st_size, 'model_bytes': model.stat().st_size,
                        'scheduler_epoch': extra['lr_scheduler']['last_epoch']})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step', type=int, choices=STEPS)
    args = parser.parse_args()
    train = ROOT / 'momentum-50'
    if args.step is None:
        assert json.loads((train / 'completed.json').read_text()) == {'arm': 'momentum', 'steps': 50}
    alpha = optimizer_receipts(train, args.step or 50)
    contract = {'alpha': alpha, 'saved': {}}
    for step in (args.step,) if args.step else STEPS:
        checkpoint = train / 'checkpoints' / f'global_step_{step}'
        contract['saved'][step] = verify_step(checkpoint, step, alpha)
        print('Momentum checkpoint verified', step, flush=True)
    suffix = f'-step{args.step}' if args.step else ''
    out = ROOT / f'checkpoint-verification{suffix}.json'
    tmp = out.with_suffix('.writing')
    tmp.write_text(json.dumps(contract, indent=2) + '\n')
    tmp.replace(out)


if __name__ == '__main__':
    main()

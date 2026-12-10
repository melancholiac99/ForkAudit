"""Replay normalized token-row energies from the deployed inverse and clipped gradients."""
import json
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path('/mnt/data5/ForkAudit/head-full-gram/formal')


def distribution(matrix):
    energy = matrix.norm(dim=1, dtype=torch.float64).square()
    return energy / energy.sum()


def row_direction(momentum, transformed):
    norm = transformed.norm(dim=1, keepdim=True)
    original = momentum.norm(dim=1, keepdim=True)
    assert torch.all((original == 0) | (norm > 0))
    return transformed * (original / norm.masked_fill(norm == 0, 1))


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    history = None
    records = []
    for step in range(1, 51):
        state = torch.load(ROOT/'geometry_states'/f'{step}.pt', map_location='cpu')
        offset = 0
        for rank in (0, 1):
            shard = torch.load(ROOT/'head_gradients'/str(step)/f'{rank}.pt', mmap=True, map_location='cpu')
            assert shard['step'] == step
            if history is None:
                history = torch.zeros(shard['shape'], device='cuda')
            grad = shard['gradient'].flatten()
            if grad.numel():
                assert shard['start'] == offset
                history.flatten().narrow(0, offset, grad.numel()).lerp_(grad.cuda(), 1-state['beta1'])
                offset += grad.numel()
        assert offset == history.numel()
        full = history @ state['inverse'].to(history)
        p, q = distribution(history), distribution(full)
        records.append(dict(step=step, tv=(p-q).abs().sum().item()/2,
                            full_row_cos=(p*q).sqrt().sum().item()))
    (HERE/'budgets.json').write_text(json.dumps(records, indent=2)+'\n')


if __name__ == '__main__':
    main()

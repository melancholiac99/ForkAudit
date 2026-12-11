"""Compare native AdamW and norm-matched Grafting on two disjoint, frozen question folds."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from preflight_replay import load_model, log_probs, objective, restore, summarize


ASSETS = Path('/root/data/forkaudit/assets/models')
CACHE = Path(os.environ.get('FORKAUDIT_DIRECTION_MODELS', '/root/localstorage/forkaudit/direction-models'))
WORLD = 4
CHUNK = 1 << 20


def model_path(name, source):
    cached = CACHE / name
    return cached if (cached / '.complete').is_file() else source


def atomic(path, value, writer):
    tmp = path.with_suffix('.partial')
    writer(value, tmp)
    tmp.replace(path)


def freeze(panel, panel_sha, target):
    """Cache the Base top-16 support, exact normalizers, and the teacher's signal."""
    base_name = 'Qwen3-1.7B-boot'
    teacher_name = 'Qwen3-4B-Non-Thinking-RL-Math-Step500'
    student = load_model(model_path(base_name, ASSETS / base_name), 'cuda', torch.float32)
    teacher = load_model(model_path(teacher_name, ASSETS / teacher_name), 'cuda', torch.float32)
    rows = []
    with torch.no_grad():
        for row in panel:
            seq = torch.tensor([row['prompt'] + row['answer']], device='cuda')
            n = len(row['answer'])
            ref, ids = log_probs(student, seq, n)
            teacher_lp, _ = log_probs(teacher, seq, n, ids)
            ref = ref.double()
            advantage = ref.softmax(-1) * (teacher_lp.double() - ref)
            rows.append((ref.cpu(), ids.cpu(), advantage.cpu()))
    atomic(target, {'panel_sha256': panel_sha, 'rows': rows}, torch.save)


def optimizer_shards(folder, layout, step):
    shards = [torch.load(folder / f'optim_world_size_{WORLD}_rank_{r}.pt',
                         map_location='cpu', mmap=True, weights_only=False) for r in range(WORLD)]
    groups = [row['param_groups'] for row in shards]
    assert all(group == groups[0] for group in groups)
    group, = groups[0]
    assert not group['amsgrad'] and not group['maximize'] and group['decoupled_weight_decay']
    assert len(group['params']) == len(layout)
    slices = {}
    for pid, items in zip(group['params'], layout, strict=True):
        states = [shard['state'][pid] for shard in shards]
        width = (sum(n for _, n in items) + WORLD - 1) // WORLD
        for row in states:
            assert int(row['step']) == step
            for key in ('exp_avg', 'exp_avg_sq'):
                assert row[key].shape == (width,) and row[key].dtype == torch.float32
        cursor = 0
        for name, n in items:
            pieces = []
            stop = cursor + n
            for rank, state in enumerate(states):
                start = max(cursor, rank * width)
                end = min(stop, (rank + 1) * width)
                if start < end:
                    pieces.append((state, start - rank * width, end - start))
            assert sum(length for _, _, length in pieces) == n
            slices[name] = pieces
            cursor += n
    return group, slices


def objective_sum(net, seq, row, ref, ids, advantage):
    scores, _ = log_probs(net, seq, len(row['answer']), ids)
    return objective(scores.double() - ref, advantage).sum()


def norms(tensors):
    squares = torch.zeros(len(tensors), device=tensors[0].device, dtype=torch.float64)
    chunks = [t.flatten().split(CHUNK) for t in tensors]
    for blocks in zip(*chunks, strict=True):
        for i, block in enumerate(blocks):
            squares[i] += block.double().square().sum()
    return squares.sqrt()


@torch.no_grad()
def variants(params, initial, group, states, step):
    """Advance a shared moment state once and vary only the adaptive direction."""
    variants = {'adam': [], 'graft': []}
    moves_squared = torch.zeros(2, device=initial[0].device, dtype=torch.float64)
    discrepancies = []
    beta1, beta2 = group['betas']
    lr, eps = group['lr'], group['eps']
    bias1, bias2 = 1 - beta1 ** (step + 1), (1 - beta2 ** (step + 1)) ** 0.5
    for (name, p), before in zip(params, initial, strict=True):
        grad = p.grad.reshape(-1)
        if step:
            m, v = [
                torch.cat([piece[key].narrow(0, start, n).to(grad.device)
                           for piece, start, n in states[name]])
                for key in ('exp_avg', 'exp_avg_sq')
            ]
        else:
            m, v = torch.zeros_like(grad), torch.zeros_like(grad)
        m.lerp_(grad, 1 - beta1)
        v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        denom = v.sqrt_().div_(bias2).add_(eps)
        adapted = (m / bias1) / denom
        target, moment_norm = norms((adapted, m))
        scale = torch.where(moment_norm > 0, target / moment_norm, 0)
        graft = m * scale.to(m.dtype)
        graft_norm, = norms((graft,))
        discrepancies.append(torch.where(target > 0, (graft_norm - target).abs() / target, graft_norm))
        decay = 1 - lr * group['weight_decay']
        adamw = before.mul(decay).view(-1).addcdiv_(m, denom, value=-lr / bias1)
        graftw = before.mul(decay).view(-1).add_(graft, alpha=-lr)
        moves_squared += norms((adamw - before.view(-1), graftw - before.view(-1))).square()
        variants['adam'].append(adamw.view_as(p))
        variants['graft'].append(graftw.view_as(p))
        p.grad = None
    error = torch.stack(discrepancies).max().item()
    assert error < 2e-6
    return variants, moves_squared.sqrt().tolist(), error


def replay(run, output, panel, panel_sha, layout, arm, checkpoint):
    start = time.monotonic()
    if checkpoint:
        source = run / f'eval-step{checkpoint}' / f'{arm}-fp32'
        net = load_model(model_path(f'{arm}-{checkpoint}-fp32', source), 'cuda', torch.float32)
        folder = run / f'{arm}-{10 if checkpoint == 10 else 50}' / 'checkpoints' / f'global_step_{checkpoint}' / 'actor'
        group, states = optimizer_shards(folder, layout, checkpoint)
    else:
        name = 'Qwen3-1.7B-boot'
        net = load_model(model_path(name, ASSETS / name), 'cuda', torch.float32)
        group = {'betas': (0.9, 0.999), 'eps': 1e-8, 'lr': 1e-6, 'weight_decay': 0.01}
        states = {}
    frozen = torch.load(output / 'frozen.pt', weights_only=True, map_location='cpu')
    assert frozen['panel_sha256'] == panel_sha
    fixed = [
        (row, torch.tensor([row['prompt'] + row['answer']], device='cuda'), ref.cuda(), ids.cuda(), advantage.cuda())
        for row, (ref, ids, advantage) in zip(panel, frozen['rows'], strict=True)
    ]
    # Balance answer lengths, keep every question in a single fold, and share the split across checkpoints.
    order = sorted(range(len(fixed)), key=lambda i: (len(panel[i]['answer']), panel[i]['qid']))
    fold_ids = tuple(tuple(sorted(order[fold::2])) for fold in (0, 1))
    params = list(net.named_parameters())
    assert dict((name, p.numel()) for name, p in params) == dict(pair for items in layout for pair in items)
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    initial = [p.detach().clone() for _, p in params]
    folds = []
    with torch.no_grad():
        baseline = {i: objective_sum(net, seq, row, ref, ids, a).item()
                    for i, (row, seq, ref, ids, a) in enumerate(fixed)}
    for source in (0, 1):
        restore(params, initial)
        source_tokens = sum(len(panel[i]['answer']) for i in fold_ids[source])
        for i in fold_ids[source]:
            row, seq, ref, ids, a = fixed[i]
            (-objective_sum(net, seq, row, ref, ids, a) / source_tokens).backward()
        norm = torch.nn.utils.clip_grad_norm_([p for _, p in params], 1.0, error_if_nonfinite=True).item()
        assert norm > 0
        updated, moves, error = variants(params, initial, group, states, checkpoint)
        held = fold_ids[1 - source]
        rows = [{'index': i, 'question': panel[i]['qid'], 'tokens': len(panel[i]['answer'])} for i in held]
        with torch.no_grad():
            for method, tensors in updated.items():
                restore(params, tensors)
                for i, row in zip(held, rows, strict=True):
                    data, seq, ref, ids, a = fixed[i]
                    row[method] = objective_sum(net, seq, data, ref, ids, a).item() - baseline[i]
        del updated
        folds.append(dict(source_fold=source, source_grad_norm=norm, source_tokens=source_tokens,
                          source_questions=[panel[i]['qid'] for i in fold_ids[source]], rows=rows,
                          adam_move=moves[0], graft_move=moves[1], max_tensor_adaptive_norm_error=error))
        print(f'{arm}:{checkpoint} fold {source} done', flush=True)
    summarize(folds)
    for row in folds:
        row['adam_gain_per_move'] = row['adam_gain'] / row['adam_move']
        row['graft_gain_per_move'] = row['graft_gain'] / row['graft_move']
    result = dict(anchor=arm, checkpoint=checkpoint, hypothetical_update=checkpoint + 1, panel_sha256=panel_sha,
                  precision='FP32 weights, updates and matmuls, FP64 clipped objective',
                  lr=group['lr'], betas=list(group['betas']), eps=group['eps'], weight_decay=group['weight_decay'],
                  seconds=time.monotonic() - start, peak_bytes=torch.cuda.max_memory_allocated(), folds=folds)
    atomic(output / f'{arm}-{checkpoint}.json', result,
           lambda value, path: path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--anchor', choices=('base', 'adam', 'graft'))
    parser.add_argument('--checkpoint', type=int, choices=(0, 10, 25, 50))
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    output = Path(__file__).resolve().parent
    panel_bytes = (args.run / 'eval-step10' / 'panel.json').read_bytes()
    panel, panel_sha = json.loads(panel_bytes), hashlib.sha256(panel_bytes).hexdigest()
    assert len(panel) == len({row['qid'] for row in panel}) == 32
    assert sum(len(row['answer']) for row in panel) == 44686
    torch.set_float32_matmul_precision('highest')
    if args.freeze:
        freeze(panel, panel_sha, output / 'frozen.pt')
    else:
        if args.anchor is None or args.checkpoint is None or (args.checkpoint == 0) != (args.anchor == 'base'):
            parser.error('Use base/0 or adam|graft/10|25|50')
        layout = json.loads((output / 'layout.json').read_text())
        replay(args.run, output, panel, panel_sha, layout, args.anchor, args.checkpoint)


if __name__ == '__main__':
    main()

"""Two-GPU matched forward-KL runs with host-resident AdamW state."""
import argparse
import math
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, STUDENT, TEACHER, data, design, hash_ids, save, template
from objective import Objective
from optimizer import archive, weights
from rollout import QUEUE, request
from train import Accumulator, local, model, prepared

FIRST = 'ea1a1fddea37b39f26ee694476178692797ab5be052764c22b0c03da9ee928eb'
BASE = '564e4957cbe550843c04131a04848eb41f8f4c65b74fbe3ef49416f635ab0306'
CHUNK = 2 ** 22


def training_ids(row, eos, stops):
    ids = row['ids']
    assert len(ids) == row['length'] and len(ids) > 0
    assert not stops.intersection(ids[:-1])
    if row['reason'] == 'length':
        # vLLM checks the token cap before checking the last ID for EOS.
        assert len(ids) == 2048
    else:
        assert row['reason'] == 'stop' and ids[-1] in stops
    return ids if ids[-1] == eos else ids + [eos]


class HostAdam:
    def __init__(self, net, checkpoint, arm):
        self.net = net
        self.checkpoint = checkpoint
        self.arm = arm
        self.step_number = 0
        if checkpoint.exists():
            obj = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
            assert obj['arm'] == arm and obj['first'] == FIRST
            self.state = obj['state']
            self.step_number = obj['step']
            with torch.no_grad():
                for param, (weight, _, _) in zip(net.parameters(), self.state, strict=True):
                    param.copy_(weight)
        else:
            self.state = []
            for param in net.parameters():
                weight = param.detach().to('cpu', torch.float32)
                self.state.append((weight, torch.zeros_like(weight), torch.zeros_like(weight)))

    @torch.no_grad()
    def update(self, grads, rows):
        step = self.step_number + 1
        norm = sum(g.norm().double().square() for g in grads).sqrt().item() / rows
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError(f'invalid gradient norm {norm}')
        scale = min(1., 1 / (norm + 1e-6)) / rows
        for param, raw, host in zip(self.net.parameters(), grads, self.state, strict=True):
            tensors = [x.flatten().split(CHUNK) for x in (*host, raw, param)]
            for weight, mean, square, grad, live in zip(*tensors, strict=True):
                w, m, v = [x.to(grad.device) for x in (weight, mean, square)]
                g = grad * scale
                m.lerp_(g, .1)
                v.mul_(.999).addcmul_(g, g, value=.001)
                denom = v.sqrt().div_((1-.999**step)**.5).add_(1e-8)
                w.mul_(1-1e-8).addcdiv_(m, denom, value=-1e-6/(1-.9**step))
                live.copy_(w)
                for dst, src in zip((weight, mean, square), (w, m, v)):
                    dst.copy_(src)
        self.step_number = step
        return norm

    def save(self):
        tmp = self.checkpoint.with_suffix('.partial')
        torch.save(dict(first=FIRST, arm=self.arm, step=self.step_number, state=self.state), tmp)
        tmp.replace(self.checkpoint)


@torch.no_grad()
def expected_stop(obj, z, h, reply):
    index = next(i for i, token in enumerate(reply) if token in obj.sstop)
    sid = reply[index]
    teacher = obj.args.head(h[-1:]).float()[0, :len(obj.args.qt)].softmax(-1)
    q = teacher[list(obj.args._bpm_teacher_stop_ids)].sum().item()
    p = z[index].float().softmax(-1)[sid].item()
    return index, sid, p, q


def fit(arm):
    assert ROOT.resolve() != Path('/mnt/data4/ForkAudit/bpm-mass') and arm in ('BPM', 'Mass')
    folder = ROOT / arm
    folder.mkdir(exist_ok=True, parents=True)
    assert design.sha(QUEUE/'first.out.json') == FIRST and design.sha(QUEUE/'Base-eval.out.json') == BASE
    train, _ = data()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    net = model(STUDENT, 0)
    teacher = model(TEACHER, 1).requires_grad_(False)
    assert all(getattr(net.config, k, 0.) == 0. for k in ('attention_dropout','resid_pdrop','embd_pdrop'))
    net.train()
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    pt, qt = [AutoTokenizer.from_pretrained(path, local_files_only=True) for path in (STUDENT, TEACHER)]
    obj = Objective(pt, qt, teacher.lm_head, 'cuda:0')
    obj.args.bpm_beta = 0.
    obj.args.bpm_stop_bridge_mode = 'bridge'
    opt = HostAdam(net, folder/'resume.pt', arm)
    acc = Accumulator(net)
    acc.measuring = False
    for step in range(opt.step_number, 50):
        start = time.monotonic()
        if step == 0:
            batch = design.read(QUEUE/'first.out.json')
        else:
            meta = weights(net, arm, step)
            token = design.read(Path(meta))['sha256']
            batch = request(f'{arm}-{step}-{token[:16]}', arm, step, 'train', meta)
        stage = train[64*step:64*(step+1)]
        assert len(batch['rows']) == len(stage) == 64
        assert hash_ids([template(pt, r['prompt']) for r in stage]) == batch['prompt_hash']
        for g in acc.full:
            g.zero_()
        rows = skipped = strict_count = stop_rows = capped_rows = 0
        total = 0.
        probe = []
        skipped_ids = []
        routing = torch.zeros(6, device='cuda:0')
        for i, (r, trajectory) in enumerate(zip(stage, batch['rows'], strict=True)):
            assert r['extra_info']['index'] == trajectory['id']
            reply = training_ids(trajectory, pt.eos_token_id, obj.sstop)
            example = prepared(obj, net, teacher, pt, qt, r['prompt'], reply)
            if example is None:
                skipped += 1
                skipped_ids.append(trajectory['id'])
                continue
            z, _, h, tids, strict = example
            g, loss, n = local(obj, arm, z, reply, tids, h, strict)
            stop = int(obj.args.last['total_stop_rows'])
            stop_rows += stop
            capped_rows += stop * (trajectory['reason'] == 'length' and trajectory['ids'][-1] not in obj.sstop)
            if arm == 'Mass' and obj.args.stats:
                routing += torch.stack(obj.args.stats).sum(0)
            if step == 0 and trajectory['reason'] not in {r['reason'] for r in probe}:
                alternate = 'Mass' if arm == 'BPM' else 'BPM'
                m, _, alternate_count = local(obj, alternate, z, reply, tids, h, strict)
                outside = torch.ones(len(g), dtype=torch.bool, device=g.device)
                outside[list(strict)] = False
                delta = (g-m).abs()
                ix, sid, p, q = expected_stop(obj, z, h, reply)
                difference = abs(g[ix,sid].item() - (p-q))
                assert alternate_count == n and stop == 1
                assert delta[outside].max().item() < 1e-6 and delta.max().item() > 0
                assert difference < 1e-4, (i, p, q, g[ix,sid].item())
                probe.append(dict(id=trajectory['id'], reason=trajectory['reason'], rows=n,
                                  stop_id=sid, p=p, q=q, gradient=g[ix,sid].item(),
                                  maximum_off_strict_delta=delta[outside].max().item()))
                del m, delta
            z.backward(g)
            rows += n
            total += loss
            strict_count += len(strict)
            del example, z, h, g, _
            if (i+1) % 16 == 0:
                print(arm, step+1, 'backward', i+1, flush=True)
        if step == 0:
            assert {r['reason'] for r in probe} == {'stop','length'}
            save(folder/'first-check.json', probe)
        norm = opt.update(acc.full, rows)
        record = dict(arm=arm, step=step+1, beta=0, loss=total/rows, grad_norm=norm,
                      rollout_key=batch['key'], trained_rows=rows, strict_rows=strict_count,
                      skipped=skipped, skipped_ids=skipped_ids, stop_rows=stop_rows, capped_stop_rows=capped_rows,
                      capped=sum(r['reason']=='length' and r['ids'][-1] not in obj.sstop for r in batch['rows']),
                      stop_at_cap=sum(r['reason']=='length' and r['ids'][-1] in obj.sstop for r in batch['rows']),
                      generated_tokens=sum(r['length'] for r in batch['rows']),
                      routing=routing.tolist(), seconds=time.monotonic()-start)
        save(folder/f'step-{step+1:02d}.json', record)
        print(record, flush=True)
        if (step+1) % 5 == 0:
            opt.save()
    meta = weights(net, arm, 50)
    archive(net, arm)
    token = design.read(Path(meta))['sha256']
    out = request(f'{arm}-eval-{token[:16]}', arm, 50, 'eval', meta)
    assert len(out['rows']) == 468
    save(folder/'evaluation.json', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=['BPM','Mass'])
    fit(parser.parse_args().arm)

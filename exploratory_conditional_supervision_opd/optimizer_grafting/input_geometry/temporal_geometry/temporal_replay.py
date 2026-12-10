"""Time-matched head gradients and feature geometry on one realized trajectory."""
import argparse
import json
import subprocess
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'kl_followup'))
from history_control import history_shift, contrasts
from compare import BASE, solve
from prepare import load_net

ROOT = Path('/mnt/data5/ForkAudit/head-full-gram/formal')
STEPS = (6, 11, 26)


def inverse(gram):
    ridge = gram.diagonal().mean()
    return torch.cholesky_inverse(torch.linalg.cholesky(gram + ridge * torch.eye(
        len(gram), dtype=gram.dtype))).float()


def load_gradient(folder, step):
    shards = [torch.load(folder / str(step) / f'{r}.pt', map_location='cpu') for r in range(2)]
    shape = shards[0]['shape']
    total = 0
    out = torch.empty(shape).flatten()
    for s in sorted(shards, key=lambda v: v['start']):
        assert s['step'] == step and s['shape'] == shape
        v = s['gradient'].flatten()
        if len(v):
            assert s['start'] == total and v.dtype == torch.float32
            out[total:total+len(v)].copy_(v)
            total += len(v)
    assert total == len(out)
    return out.reshape(shape)


def accumulate(state, grad, gram, beta):
    # All three use zero initial state and the same exponential weights.
    m, c, u = state
    m.lerp_(grad, 1-beta)
    c.lerp_(gram, 1-beta)
    u.addmm_(grad, inverse(gram), beta=beta, alpha=1-beta)


def observations(model, teacher, rows):
    cache = []
    for row in rows:
        ids = torch.tensor(row['prompt'] + row['answer'].tolist()[:-1])[None]
        n = len(row['answer'])
        h = model.model(ids, use_cache=False).last_hidden_state[0,-n:].contiguous()
        lp = (h @ model.lm_head.weight.T).double().log_softmax(-1)
        q = teacher(ids, use_cache=False, logits_to_keep=n).logits[0].double().log_softmax(-1)
        p16, ix = lp.topk(16)
        adv = p16.softmax(-1) * (q.gather(1, ix) - p16)
        cache.append((h, lp, ix, adv))
    return cache


def measure(cache, direction, target):
    rows = []
    fisher = []
    for h, lp, ix, adv in cache:
        d = -(h @ direction.T).double()
        prob = lp.exp()
        d -= (prob * d).sum(1, keepdim=True)
        fisher.append((prob*d.square()).sum(1).mean().item())
        rows.append((lp, d, d.gather(1,ix), adv))
    scale, obs = solve(rows, target, np.sqrt(2*target / np.mean(fisher)))
    return dict(scale=scale, observations=obs.tolist(), gain=obs[:,0].mean())


@torch.inference_mode()
def main(target_step):
    torch.set_num_threads(6)
    bank = torch.load(BASE.parents[1] / 'conditional-feedback/diagnostic.pt', map_location='cpu')
    teacher = load_net(BASE.parent/'teacher', 'cpu')
    state = None
    for step in range(1,target_step+1):
        grad = load_gradient(ROOT/'head_gradients', step)
        meta = torch.load(ROOT/'geometry_states'/f'{step}.pt',map_location='cpu')
        c, beta = meta['batch_gram'], meta['beta1']
        if state is None:
            state = (torch.zeros_like(grad), torch.zeros_like(c), torch.zeros_like(grad))
        accumulate(state, grad, c, beta)
        if step != target_step:
            continue
        model = load_net(ROOT/f'curve-export-{step-1}', 'cpu')
        cache = observations(model,teacher,bank)
        del model
        m, csum, u = state
        cinv = inverse(c)
        logs = (ROOT/'geometry.jsonl').read_text().splitlines()
        target = next(r['target_kl'] for r in map(json.loads,reversed(logs)) if r['step']==step)
        arms={}
        for name in ('grafting','history_current','current_current','filter_then_average','joint_average','deployed'):
            if name=='grafting': direction=m
            elif name=='history_current': direction=m@cinv
            elif name=='current_current': direction=grad@cinv
            elif name=='filter_then_average': direction=u
            elif name=='joint_average': direction=m@inverse(csum/(1-beta**step))
            else: direction=m@meta['inverse']
            arms[name]=measure(cache,direction,target)
            del direction
        # Same present-day term as filter_then_average (up to a common scale).
        old_inverses = [inverse(torch.load(ROOT/'geometry_states'/f'{j}.pt',
                       map_location='cpu')['batch_gram']) for j in range(1,step)]
        current = grad@cinv
        def past_gradient(j):
            return load_gradient(ROOT/'head_gradients',j+1)
        for name,shift in [('shift_plus',1),('shift_minus',-1)]:
            direction=history_shift(current,old_inverses,past_gradient,beta,shift)
            arms[name]=measure(cache,direction,target)
            del direction
        held_contrasts=contrasts(arms,'filter_then_average','current_current','joint_average')
        pairs={}
        draws=np.random.default_rng(42).integers(len(bank),size=(10000,len(bank)))
        for name, arm in arms.items():
            obs=np.asarray(arm['observations'])
            # KL target comes from training rows and is fixed under held-prompt resampling.
            adjusted=obs[:,0]-(obs[:,1]-obs[:,1].mean())*obs[:,2].mean()/obs[:,3].mean()
            for other in ('history_current','current_current'):
                ref=np.asarray(arms[other]['observations'])
                delta=adjusted-ref[:,0]+(ref[:,1]-ref[:,1].mean())*ref[:,2].mean()/ref[:,3].mean()
                pairs[f'{name}-{other}']=[delta.mean(),*np.quantile(delta[draws].mean(1),[.025,.975])]
        output=dict(step=step,target=target,beta=beta,qids=[str(r['qid']) for r in bank],arms=arms,pairs=pairs,history_paired_minus=held_contrasts)
        path=ROOT/f'temporal-{step}.json'
        tmp=path.with_suffix('.partial')
        tmp.write_text(json.dumps(output,allow_nan=False))
        tmp.replace(path)
        del cache


def ready(step):
    # The curve receipt is atomic and certifies that the prior export was loaded.
    if not (ROOT/f'curve-{step-1}.json').is_file():
        return False
    for n in range(1,step+1):
        if not (ROOT/'geometry_states'/f'{n}.pt').is_file():
            return False
        if not all((ROOT/'head_gradients'/str(n)/f'{rank}.pt').is_file() for rank in (0,1)):
            return False
    log = ROOT/'geometry.jsonl'
    if not log.exists():
        return False
    # A worker may be appending the final line during this read.
    return any(json.loads(line)['step']==step for line in log.read_text().splitlines(keepends=True)
               if line.endswith('\n'))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--step', type=int, choices=STEPS)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    for step in (STEPS if args.step is None else [args.step]):
        if (ROOT/f'temporal-{step}.json').exists():
            continue
        if args.wait:
            while not ready(step):
                time.sleep(20)
            # Release the teacher model, directions and evaluation cache between steps.
            subprocess.run([sys.executable, __file__, '--step', str(step)], check=True)
        else:
            if not ready(step):
                parser.exit(2,f'Missing inputs for Full Gram update {step}\n')
            main(step)

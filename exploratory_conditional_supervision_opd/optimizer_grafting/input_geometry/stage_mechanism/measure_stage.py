"""Separate donor geometry, momentum history and infinitesimal policy response."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'kl_followup'))
from compare import BASE, DELAY, HEAD, WORK, directions, gram, panels, solve


def inverse(c):
    ridge = c.diag().mean()
    eig, vec = torch.linalg.eigh(c)
    return (vec * (ridge / (eig + ridge))) @ vec.T


@torch.inference_mode()
def run(step, transplant=False):
    update = 1 if step == 1 else 26
    original, independent = panels(step)
    x0 = original['student'][:4096]
    weight, moment, _, _, _ = directions(step, x0)
    other = torch.load(WORK / str(25 if step == 1 else 1) / 'features.pt')['student'][:4096]
    native = inverse(gram(x0) / len(x0))
    swapped = inverse(gram(other) / len(other))
    arms = {'moment': (moment, None), 'full': (moment, native), 'swap': (moment, swapped)}
    if step == 25:
        current = torch.load(DELAY / 'B' / f'{HEAD}.pt', map_location='cpu')
        current.mul_(moment.norm().item() / current.norm().item())
        arms.update(current=(current, None), current_full=(current, native))
    if transplant:
        other_step = 25 if step == 1 else 1
        _, other_moment, _, _, _ = directions(other_step, other)
        arms = {'transplant': (other_moment, None),
                'transplant_full': (other_moment, native if step == 1 else swapped)}
    with safe_open(str(BASE.parent / 'teacher/model.safetensors'), framework='pt') as f:
        teacher = f.get_tensor(HEAD).float()
    archive = json.loads((HERE.parent / 'kl_followup' / f'comparison{update}.json').read_text())
    result = {}
    for label, data in [('original', original), ('independent', independent)]:
        pos = 4096 if label == 'original' else 0
        cache = []
        for n in data['lengths']:
            x = data['student'][pos:pos+n]
            y = data['teacher'][pos:pos+n]
            pos += n
            lp = (x @ weight.T).double().log_softmax(1)
            p, ix = lp.topk(16)
            q = (y @ teacher.T).double().log_softmax(1).gather(1, ix)
            cache.append((x, lp, ix, p.softmax(1) * (q-p)))
        result[label] = dict(qids=data['qids'], arms={})
        target = archive['panels'][label]['target']
        for name, (drive, transform) in arms.items():
            rows, local = [], []
            for x, lp, ix, a in cache:
                h = x if transform is None else (x.double() @ transform).float()
                d = (h @ drive.T).double()
                prob = lp.exp()
                d -= (prob*d).sum(1, keepdim=True)
                selected = d.gather(1, ix)
                slope = (a*selected).sum(1).mean().item()
                fisher = (prob*d.square()).sum(1).mean().item()
                local.append([slope, fisher])
                rows.append((lp, d, selected, a))
            slope, fisher = np.mean(local, axis=0)
            dose, finite = solve(rows, target, float(np.sqrt(2*target/fisher)))
            if name in ('moment','full'):
                old = archive['panels'][label]['arms']['graft' if name=='moment' else 'full']
                np.testing.assert_allclose(finite[:,:2], np.array(old['observations'])[:,:2], atol=8e-8)
            result[label]['arms'][name] = dict(dose=dose, observations=finite.tolist(), local=local)
            print(update,label,name,finite[:,0].mean(),slope/np.sqrt(fisher),flush=True)
            del rows
        del cache
    (HERE / (('cross' if transplant else 'step') + f'{update}.json')).write_text(json.dumps(result, allow_nan=False)+'\n')


if __name__ == '__main__':
    torch.set_num_threads(8)
    for state in (1,25):
        run(state, transplant='--transplant' in sys.argv)

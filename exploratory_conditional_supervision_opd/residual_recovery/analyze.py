"""Fixed-support behavioral recovery, with whole-prompt paired uncertainty."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'functional_only'))
from functional import components

ARMS = ('Base', 'Teacher', 'A', 'F', 'M', 'R', 'C', 'G')
RNG_SEED = 20261124


def remove_affine(change, z, w):
    center = z - (w*z).sum(-1, keepdim=True)
    change = change - (w*change).sum(-1, keepdim=True)
    var = (w*center.square()).sum(-1, keepdim=True)
    slope = (w*center*change).sum(-1, keepdim=True) / torch.where(var > 0, var, 1.)
    return change - slope*center


def raw_targets(z, t, logp, logq, w):
    a = w*(logq-logp)
    _, _, r = components(logp, a)
    h = -w*(w.log() - (w*w.log()).sum(-1, keepdim=True))
    h -= h.mean(-1, keepdim=True)
    columns = torch.stack([torch.ones_like(z), z-z.mean(-1, keepdim=True), w, h], -1)
    norms = columns.norm(dim=-2, keepdim=True)
    u, singular, _ = torch.linalg.svd(columns / torch.where(norms > 0, norms, 1.), full_matrices=False)
    keep = singular > singular[..., :1]*1e-10
    q = u*keep.unsqueeze(-2)
    perpendicular = r - (q @ (q.transpose(-1, -2) @ r.unsqueeze(-1))).squeeze(-1)
    return r, perpendicular, keep.sum(-1)


def ranking(z, t, x):
    i, j = torch.triu_indices(16, 16, 1)
    base_gap, teacher_gap, model_gap = [a[..., i]-a[..., j] for a in (z,t,x)]
    base_agree = (1 + base_gap.sign()*teacher_gap.sign())/2
    model_agree = (1 + model_gap.sign()*teacher_gap.sign())/2
    change = model_agree-base_agree
    out = {}
    for name, mask in [('all', teacher_gap != 0), ('close', (teacher_gap != 0) & (base_gap.abs() <= math.log(1.25)))]:
        out[name+'_gained'] = (change.clamp_min(0)*mask).sum((1,2))
        out[name+'_lost'] = ((-change).clamp_min(0)*mask).sum((1,2))
        out[name+'_pairs'] = mask.sum((1,2))
    return out


def measured(s):
    # Division by zero for a zero update leaves the directional cosine undefined.
    cosden = np.sqrt(s['signal']*s['move'])
    return dict(recovery=1-s['error']/s['signal'], slope=s['dot']/s['signal'],
                cosine=np.divide(s['dot'],cosden,out=np.full_like(cosden,np.nan),where=cosden>0),
                norm_ratio=np.sqrt(s['move']/s['signal']), raw_slope=s['raw_dot']/s['raw_energy'],
                strict_slope=s['strict_dot']/s['strict_energy'],
                rank_net=(s['all_gained']-s['all_lost'])/s['all_pairs'],
                close_net=(s['close_gained']-s['close_lost'])/s['close_pairs'])


def interval(value, draws):
    if not np.isfinite(value):
        return None
    assert np.isfinite(draws).all()
    return dict(value=float(value), ci95=np.quantile(draws,[.025,.975]).tolist())


def analyze(files, tag, indices):
    def tensor(key, arm):
        return torch.from_numpy(files[arm][key]).double()
    z, t = tensor(tag,'Base'), tensor(tag,'Teacher')
    w = z.softmax(-1)
    target = remove_affine(t-z,z,w)
    raw, strict, rank = raw_targets(z,t,z-tensor(tag+'_logZ','Base')[...,None],
                                    t-tensor(tag+'_logZ','Teacher')[...,None],w)
    per_question = {}
    results = {}
    reps = {}
    def sum_rows(v): return v.sum(dim=(1,2))
    for arm in ARMS:
        x = tensor(tag,arm)
        move = remove_affine(x-z,z,w)
        per = dict(signal=sum_rows(w*target.square()), move=sum_rows(w*move.square()),
                   error=sum_rows(w*(move-target).square()), dot=sum_rows(w*target*move),
                   raw_dot=sum_rows(raw*(x-z)), raw_energy=sum_rows(raw.square()),
                   strict_dot=sum_rows(strict*(x-z)), strict_energy=sum_rows(strict.square()),
                   **ranking(z,t,x))
        per = {k:v.numpy() for k,v in per.items()}
        per_question[arm] = {k:v.tolist() for k,v in per.items()}
        point = measured({k:v.sum() for k,v in per.items()})
        draws = measured({k:v[indices].sum(1) for k,v in per.items()})
        results[arm] = {k:interval(val,draws[k]) for k,val in point.items()}
        reps[arm] = draws
    comparisons = {}
    for x,y in [('F','M'),('F','A'),('F','R'),('R','A'),('C','A'),('G','A')]:
        comparisons[x+'-'+y] = {k:interval(results[x][k]['value']-results[y][k]['value'],reps[x][k]-reps[y][k])
                                for k in ('recovery','slope','rank_net','close_net','raw_slope','strict_slope')}
    if results['A']['recovery']['ci95'][0] > 0:
        for arm in ARMS:
            results[arm]['relative_to_A'] = interval(results[arm]['recovery']['value']/results['A']['recovery']['value'],
                                                      reps[arm]['recovery']/reps['A']['recovery'])
    for key in ('raw_slope', 'strict_slope'):
        if results['A'][key]['ci95'][0] > 0:
            for arm in ARMS:
                results[arm][key+'_over_A'] = interval(
                    results[arm][key]['value']/results['A'][key]['value'], reps[arm][key]/reps['A'][key])
    signal = (w*target.square()).sum(-1)
    summary=dict(arms=results, comparisons=comparisons,
                 residual_teacher_logit_energy=float(signal.sum()),
                 strict_over_raw_energy=float(strict.square().sum()/raw.square().sum()),
                 ranks={str(i):int((rank==i).sum()) for i in rank.unique().tolist()},
                 pair_counts={k:sum(v) for k,v in per_question['F'].items() if k.endswith('_pairs')},
                 positive_prompt_counts={arm:int((np.array(s['error'])<np.array(s['signal'])).sum())
                                         for arm,s in per_question.items()})
    return summary, per_question


def main():
    torch.set_num_threads(1)
    files = {a:np.load(HERE/f'{a}.npz') for a in ARMS}
    ids = files['Base']['ids']
    assert ids.shape==(32,64,16) and len(set(files['Base']['qid']))==32
    assert np.all(np.diff(np.sort(ids,axis=-1),axis=-1)>0)
    for data in files.values():
        assert np.array_equal(data['ids'],ids) and np.array_equal(data['qid'],files['Base']['qid'])
    indices=np.random.default_rng(RNG_SEED).integers(0,32,(10000,32))
    results, per = {}, {'qid':files['Base']['qid'].tolist()}
    for tag in ('fp32','bf16'):
        results[tag], per[tag] = analyze(files,tag,indices)
        for arm, expected in [('Base',0.),('Teacher',1.)]:
            assert abs(results[tag]['arms'][arm]['recovery']['value']-expected)<1e-12
    (HERE/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    (HERE/'per_prompt.json').write_text(json.dumps(per,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()

import argparse
import json
import subprocess
import sys

import numpy as np
import torch
from frozen_data import load
from runtime_common import HERE, ROOT, save, sha
from sparse import ARMS, basis, draw, signal

sys.path.insert(0, str(HERE.parent/'functional_only'))
from functional import components


def weighted_summary(x, w):
    if not w.numel():
        return None
    v = x.abs().numpy().reshape(-1)
    mass = w.numpy().reshape(-1)
    order = np.argsort(v)
    cumulative = np.cumsum(mass[order])
    idx = np.searchsorted(cumulative, np.array([.5, .99, .999]) * cumulative[-1])
    return dict(zip(('median', 'p99', 'p999', 'max'), [*v[order[idx]], v.max()]))


def analyze(s, t, ids, tokens):
    s, t = s.double(), t.double()
    d = t - s
    w, e = basis(s)
    centered_e = e - (w*e).sum(-1, keepdim=True)
    beta = d * centered_e
    a = w * d
    m, h, _ = components(s, a)
    expected = {arm: torch.zeros_like(a) for arm in ARMS}
    fnorm = torch.empty_like(a)
    for i in range(16):
        rank = torch.full_like(ids[:, :1], i).long()
        for arm in ARMS:
            v = signal(s, rank, d[:, i:i+1], arm)
            expected[arm] += w[:, i:i+1] * v
            if arm == 'Functional-1':
                fnorm[:, i] = v.norm(dim=1)
    errors = {}
    for arm, ref in zip(ARMS, (a, m+h), strict=True):
        torch.testing.assert_close(expected[arm], ref, atol=1e-11, rtol=1e-11)
        errors[arm] = (expected[arm]-ref).abs().max().item()
    def variance(x):
        return (w * (x-(w*x).sum(1, keepdim=True)).square()).sum(1)
    tiers = {}
    for label, mask in [('all', w[:, 0] >= 0), ('top1_ge_095', w[:, 0] >= .95),
                        ('top1_lt_095', w[:, 0] < .95)]:
        tiers[label] = dict(n=int(mask.sum()), abs_d=weighted_summary(d[mask], w[mask]),
                            abs_beta=weighted_summary(beta[mask], w[mask]),
                            functional_norm=weighted_summary(fnorm[mask], w[mask]))
    matches = ids == tokens[:, None]
    hit = matches.any(1)
    assert matches.sum(1).max() == 1
    rank = matches[hit].long().argmax(1, keepdim=True)
    rand = draw(s, 42001)[hit]
    probe = {}
    for lbl, value in [('mu', d), ('beta', beta)]:
        target = (w[hit]*value[hit]).sum(1)
        probe[lbl] = {}
        for name, query in [('rollout', rank), ('independent', rand)]:
            error = value[hit].gather(1, query).flatten() - target
            probe[lbl][name] = dict(bias=float(error.mean()), mse=float(error.square().mean()))
    head = s.exp().sum(1)
    return dict(states=len(s), max_expectation_error=errors, mean_conditional_variance={
        'mu':float(variance(d).mean()), 'beta':float(variance(beta).mean())}, tails=tiers,
        rollout=dict(hits=int(hit.sum()), misses=int((~hit).sum()), coverage=float(hit.double().mean()),
                     expected_coverage=float(head.mean()), observed_rank_count=matches.sum(0).tolist(),
                     expected_rank_count=s.exp().sum(0).tolist(), on_hit=probe))


def main(stage):
    b = load(stage)
    valid = b['response_mask'].bool()
    report = analyze(*(b[k][valid] for k in ('student_top_k_log_probs','teacher_on_student_log_probs',
                                               'student_top_k_ids','responses')))
    report['checkpoint'] = stage
    report['seed'] = 42001
    report['worktree_head'] = subprocess.check_output(['git','-C',str(HERE),'rev-parse','HEAD'],text=True).strip()
    report['sources'] = {name:sha(HERE/name) for name in ('local.py','sparse.py','frozen_data.py')}
    report['frozen_input'] = json.loads((HERE.parent/'mechanism/aggregation/results.json').read_text())[stage]['batch']
    save(HERE / f'local_{stage}.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['base','A25'])
    main(parser.parse_args().stage)

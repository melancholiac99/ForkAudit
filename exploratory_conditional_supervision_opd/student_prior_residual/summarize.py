import json
import math
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data3/ForkAudit/fork-branched-opd/student-prior-residual')


def read(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def describe(x):
    return dict(mean=statistics.mean(x),mcse=statistics.stdev(x)/math.sqrt(len(x)),median=statistics.median(x),
                minimum=min(x),maximum=max(x))


def stage_summary(stage):
    run=ROOT/stage
    rows=records(run/'raw.jsonl')
    assert rows[0]['label']=='A'
    masks=records(run/'mask.jsonl')
    seeds=[r['seed'] for r in masks]
    assert len(seeds) in (8,16) and seeds==list(range(20261230,20261230+len(seeds)))
    assert len(rows)==1+2*len(seeds) and len(records(run/'driver.jsonl'))==1
    arms={}
    energies={}
    for arm in ('I-Anchor','Residual'):
        selected=[r for r in rows if r['label'].startswith(arm+':')]
        assert [int(r['label'].split(':')[1]) for r in selected]==seeds
        summaries={}
        for level in ('logit','gradient','update'):
            obs=[r[level] for r in selected if level in r]
            if level=='update':
                assert len(obs)==(2 if stage=='base' else 0)
            if obs:
                summaries[level]={k:describe([r[k] for r in obs]) for k in ('nmse','norm','cosine')}
                summaries[level]['nrmse']=math.sqrt(summaries[level]['nmse']['mean'])
        energies[arm]=[r['gradient']['nmse'] for r in selected]
        arms[arm]=summaries
    direct,res=energies.values()
    paired=describe([r-i for r,i in zip(res,direct,strict=True)])
    mean_i=statistics.mean(direct)
    paired['variance_reduction']=-paired['mean']/mean_i
    gate=paired['variance_reduction']>=.20 and paired['mean'] < -2*paired['mcse']
    cost=records(run/'cost.jsonl')
    return dict(batch=read(run/'batch.json'),mass=read(run/'mass.json'),arms=arms,reference=rows[0],
                paired=paired,pass_gate=gate,seeds_and_mask_hashes=masks,raw_draws=rows[1:],
                timings=read(run/'timing.json'),build_seconds={k:describe([r['build_seconds'] for r in cost if r['arm']==k]) for k in arms})


def main():
    stages={s:stage_summary(s) for s in ('base','A25')}
    out={'stages':stages,'training_eligible':all(v['pass_gate'] for v in stages.values())}
    (HERE/'frozen_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for stage,d in stages.items():
        print(stage,d['paired'],d['mass'])
        for name,r in d['arms'].items():
            print(name,r['logit']['nrmse'],r['gradient']['nmse'],r['gradient']['nrmse'],r.get('update',{}).get('nrmse'))


if __name__=='__main__':
    main()

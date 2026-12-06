import json
import math
import statistics as st
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data3/ForkAudit/fork-branched-opd/candidate-sampling')
ARMS=('I','S','C-Random','C-Similar')


def records(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def summary(x):
    return dict(mean=st.mean(x),mcse=st.stdev(x)/math.sqrt(len(x)),min=min(x),max=max(x),median=st.median(x))


def stage_result(stage):
    run=ROOT/stage
    rows=records(run/'raw.jsonl')
    groups=records(run/'groups.jsonl')
    assert rows[0]['label']=='A'
    result={}
    estimates={}
    for arm in ARMS:
        subset=[r for r in rows if r['label'].startswith(arm+':')]
        seeds=[int(r['label'].split(':')[1]) for r in subset]
        assert len(seeds) in (8,16) and seeds==list(range(20261230,20261230+len(seeds)))
        result[arm]={}
        for level in ('logit','gradient','update'):
            selected=[r for r in subset if level in r]
            if not selected:
                continue
            nmse=summary([r[level]['nmse'] for r in selected])
            result[arm][level]=dict(nmse=nmse,nrmse=math.sqrt(nmse['mean']),
                norm=summary([r[level]['norm'] for r in selected]),cosine=summary([r[level]['cosine'] for r in selected]))
        estimates[arm]=[r['gradient']['nmse'] for r in subset]
        g=[r for r in groups if r['arm']==arm]
        result[arm]['grouping']={k:st.mean(r[k] for r in g) for k in
                ('conditional_l1','same_trajectory_pair','all_one_trajectory','fallback','tail','group_seconds','traced_group_peak_bytes')}
        result[arm]['grouping']['rank_match']=[st.mean(r['rank_match'][i] for r in g) for i in range(16)]
    contrasts={}
    for a,b in [('S','I'),('C-Random','I'),('C-Similar','I'),('C-Similar','C-Random')]:
        d=summary([x-y for x,y in zip(estimates[a],estimates[b],strict=True)])
        d['fractional_change']=d['mean']/st.mean(estimates[b])
        contrasts[a+' minus '+b]=d
    return dict(batch=json.loads((run/'batch.json').read_text()),arms=result,paired_parameter_nmse=contrasts,
                reference=rows[0],draws=rows[1:],group_draws=groups,
                seconds=json.loads((run/'timing.json').read_text())['elapsed_s'])


def main():
    data={s:stage_result(s) for s in ('base','A25')}
    passing=[]
    for a in ('C-Random','C-Similar'):
        changes=[d['paired_parameter_nmse'][a+' minus I'] for d in data.values()]
        if all(x['fractional_change']<=-.20 and x['mean'] < -2*x['mcse'] for x in changes):
            passing.append(a)
    choice=passing[0] if passing else None
    if len(passing)==2 and all(d['paired_parameter_nmse']['C-Similar minus C-Random']['mean']<0 for d in data.values()):
        choice='C-Similar'
    (HERE/'frozen_results.json').write_text(json.dumps(dict(stages=data,passing=passing,selected=choice),indent=2,allow_nan=False)+'\n')
    for s,d in data.items():
        for a,r in d['arms'].items():
            print(s,a,'logit',r['logit']['nmse']['mean'],'param',r['gradient']['nmse']['mean'],'rms',r['gradient']['nrmse'])
        print(d['paired_parameter_nmse'])
    print('selected:',choice)


if __name__=='__main__':
    main()

"""Verify isolation and calibration choices, then compute question-paired contrasts."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/'full_model_pc'
S0=.03580513411432603


def read(where):
    return json.loads(where.read_text())


def analyze(stage):
    old=read(PREVIOUS/(stage+'_prompts.json'));new=read(HERE/(stage+'_inputs.json'))
    historical=read(HERE.parent/'predictor_corrector_preflight/results.json')['blocks']
    assert len(new)==64 and len({r['id'] for r in old+new})==len(old)+64
    assert len({tuple(r['prompt']) for r in old+new})==len(old)+64
    for r in new:
        assert f"q{r['id']}" not in historical and len(r['tokens'])==24
        assert hashlib.sha256(np.asarray(r['prompt'],dtype='<i4').tobytes()).hexdigest()==r['sha']
    lock=read(HERE/(stage+'_cal.json'));scores=read(HERE/(stage+'_test.json'))
    cal={k:np.array(v['values']) for k,v in lock['cal'].items()}
    test={k:np.array(v['values']) for k,v in scores['test'].items()}
    for data,n in ((cal,16),(test,48)):
        assert all(x.shape==(n,3) and np.isfinite(x).all() for x in data.values())
        assert abs(data['zero']).max()<1e-4
    ref=lock['reference']
    assert ref==max((k for k in cal if k=='zero' or k.startswith('pooled/')),key=lambda k:cal[k][:,1].mean())
    for label,refarm in [('primary',ref),('AA','AA'),('free',None)]:
        for kind in ('original','residual'):
            names=[k for k in cal if k=='AA' or k.startswith(kind+'/')]
            if refarm:
                base=cal[refarm].mean(0)[1:]
                names=[k for k in names if min(base)>0 and min(cal[k].mean(0)[1:]/base-[.95,.90])>=0]
            assert (max(names,key=lambda k:cal[k][:,0].mean()) if names else None)==lock['choices'][label][kind]
    for k,row in scores['test'].items():
        scale=0 if k=='zero' else float(k.split('/')[1]) if k.startswith('pooled/') else 1.
        assert abs(row['path']-scale*S0)<1e-5 and row['net']<=row['path']+1e-6
    assert min(scores['pairs'])>0 and scores['params']==1777088000
    means={k:x.mean(0) for k,x in test.items()}
    draws=np.random.default_rng(42).integers(0,48,(10000,48))
    def paired(a,b):
        d=test[a][:,0]-test[b][:,0]
        return [float(d.mean()),*np.quantile(d[draws].mean(1),[.025,.975]).tolist()]
    summaries={}
    for label,choice in lock['choices'].items():
        orig,res=choice['original'],choice['residual']
        base='AA' if label=='AA' else ref
        contrasts={}
        if res:
            comparators=['AA',ref,'workA',orig]
            comparators.append(res.replace('residual','original'))
            contrasts={k:paired(res,k) for k in comparators if k is not None}
        retention=(means[res][1:]/means[base][1:]).tolist() if res and min(means[base][1:])>0 else None
        summaries[label]=dict(choice=choice,paired=contrasts,retention=retention,
            passes=bool(orig and retention and min(np.array(retention)-[.95,.90])>=0 and
                         min(contrasts[k][1] for k in ('AA',ref,'workA',orig))>0))
    return dict(tuned_A=ref,means={k:v.tolist() for k,v in means.items()},outcomes=summaries,
                pure=paired('residual/1','original/1'),n_test_pairs=sum(scores['pairs'][16:]),
                replay=lock['replay'],calibration_means={k:v.mean(0).tolist() for k,v in cal.items()})


def main():
    outputs={stage:analyze(stage) for stage in ('Base','A25')}
    assert [r['id'] for r in read(HERE/'Base_inputs.json')]==[r['id'] for r in read(HERE/'A25_inputs.json')]
    (HERE/'summary.json').write_text(json.dumps(outputs,indent=2,allow_nan=False)+'\n')
    for stage,r in outputs.items():
        print(stage,r['tuned_A'],r['pure'],r['outcomes'])


if __name__=='__main__':
    main()

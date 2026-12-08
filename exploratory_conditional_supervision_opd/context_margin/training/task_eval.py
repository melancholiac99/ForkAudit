"""Use the historical long benchmark shards, decoding and grader unchanged."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
import run_sequence as history


def summary(root):
    locations={'Base':(history.SHORT,'B0'),'A':(history.SHORT,'short50'),
               'F':(history.BASE.parent/'functional-only','Functional-only'),
               'M':(history.BASE.parent/'mu-only','Mu-only'),
               **{a:(root,a) for a in ('Mean','Difference')}}
    rng=np.random.default_rng(42)
    out={}; diff={}
    for task in history.TASKS:
        n,k=(500,2) if task=='math500' else (30,12)
        draw=rng.integers(n,size=(10000,n)); estimates={};out[task]={}
        for arm,(where,name) in locations.items():
            v=np.full((n,k,3),np.nan)
            for lane in range(4):
                assert history.verified(where,name,task,lane)
                with gzip.open(where/'evaluation'/name/task/f'{lane}.jsonl.gz','rt') as f:
                    for line in f:
                        row=json.loads(line);q,j=row['question'],row['sample']
                        assert q%4==lane and np.isnan(v[q,j,0])
                        v[q,j]=[row['correct'],row['length'],not row['answer']]
            assert np.isfinite(v).all()
            out[task][arm]=dict(zip(('accuracy','length','missing'),v.mean((0,1))))
            qs=v[:,:,0].mean(1);estimates[arm]=np.r_[qs.mean(),qs[draw].mean(1)]
        diff[task]=estimates['Difference']-estimates['Mean']
    diff['aime_macro']=(diff['aime24']+diff['aime25'])/2
    out['aime_macro']={a:float((out['aime24'][a]['accuracy']+out['aime25'][a]['accuracy'])/2) for a in locations}
    out['paired_difference_pp']={k:[v[0]*100,*np.quantile(v[1:]*100,[.025,.975])] for k,v in diff.items()}
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--shard',nargs=3,metavar=('ARM','TASK','LANE'))
    p.add_argument('--model',type=Path)
    a=p.parse_args()
    if a.shard:
        arm,task,lane=a.shard
        assert arm in ('Mean','Difference') and task in history.TASKS and 0<=int(lane)<4
        sys.path.insert(0,str(HERE.parents[2]/'exploratory_selfrl_opd'))
        import benchmark
        benchmark.ROOT=a.root
        benchmark.model_path=lambda _:a.model
        benchmark.shard(arm,task,int(lane))
    else:
        print(json.dumps(summary(a.root),indent=2))

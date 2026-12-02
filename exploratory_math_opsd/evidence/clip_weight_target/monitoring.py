import gzip
import json
from pathlib import Path
import numpy as np
from train import HERE,WORK,save
from objective import ARMS


def distribution(v):
    return dict(n=len(v),mean=float(v.mean()),quantiles={str(q):float(np.quantile(v,q)) for q in (0,.01,.1,.25,.5,.75,.9,.99,1)}) if len(v) else dict(n=0)


def summary(arm,steps):
    folder=WORK/arm
    chunks=[np.load(folder/'metrics'/f'{s:03}-{rank}-{micro}.npy') for s in steps for rank in range(2) for micro in range(4)]
    mat=np.concatenate(chunks)
    n,Q,kl,h,agree,f1,f2,t1,t2=mat.T
    active=n>0
    stats=dict(positions=len(n),clipped_fraction=float(active.mean()),A_size=distribution(n),Q=distribution(Q),
               Q_nonempty_A=distribution(Q[active]),Q_below_one_millionth_fraction=float((Q<1e-6).mean()),
               Q_histogram=np.histogram(Q.clip(0,1),bins=np.linspace(0,1,101))[0].tolist(),
               Q_histogram_nonempty=np.histogram(Q[active].clip(0,1),bins=np.linspace(0,1,101))[0].tolist(),
               Q_histogram_edges=np.linspace(0,1,101).tolist(),FKL=float(kl.mean()),entropy=float(h.mean()),top1=float(agree.mean()))
    for norm,f,t in [('L1',f1,t1),('L2',f2,t2)]:
        sizes={'Noclip':f,'WeightOnly':Q*f,'TargetOnly':t,'R':Q*t}
        new=sizes[arm[2:]]
        sums={k:float(v.sum(dtype=np.float64)) for k,v in sizes.items()}
        stats[norm]=dict(totals=sums,ratios_of_totals={k:sums[arm[2:]]/sums[k] for k in ('Noclip','R')},
                         ratios_at_positions={k:distribution(new[v>0]/v[v>0]) for k,v in sizes.items() if k in ('Noclip','R')})
    roll=[json.loads(l) for rank in range(2) for l in (folder/f'stats-{rank}.jsonl').read_text().splitlines() if json.loads(l)['step'] in steps]
    assert len(roll)==len(steps)*8
    count=sum(x['stop']+x['length'] for x in roll)
    assert count==len(steps)*32
    stats.update(stop=sum(x['stop'] for x in roll)/count,cap=sum(x['length'] for x in roll)/count,
                 mean_length=sum(x['generated_tokens'] for x in roll)/count)
    return stats


def main():
    first={}; windows={}
    for arm in ARMS:
        folder=WORK/arm
        state=json.loads((folder/'checkpoint-100/trainer_state.json').read_text())
        history=[dict(step=r['step'],grad_norm=r['grad_norm'],clipped=r['grad_norm']>.1,lr=r['learning_rate']) for r in state['log_history'] if 'grad_norm' in r]
        assert {r['step'] for r in history}==set(range(1,101))
        first[arm]=summary(arm,[1])
        windows[arm]=dict(windows={str(k):summary(arm,range(k-24,k+1)) for k in (25,50,75,100)},
                          optimizer=history,scheduled_steps=state['max_steps'],receipt=json.loads((folder/'trained.json').read_text()))
        for path in (folder/'train.log',folder/'stats-0.jsonl',folder/'stats-1.jsonl'):
            (HERE/(arm+'-'+path.name+'.gz')).write_bytes(gzip.compress(path.read_bytes(),mtime=0))
    save(HERE/'first_batch.json',first);save(HERE/'training.json',windows)
if __name__=='__main__':main()

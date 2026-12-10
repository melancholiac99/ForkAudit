"""Compare finite-step curves only where their measured forward KL overlaps."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def compare(curve, ref, indices):
    # Interpolate in sqrt(KL), locally proportional to step for small updates.
    x=curve[:,indices,1].mean(axis=2).T
    y=curve[:,indices,0].mean(axis=2).T
    target=ref[indices,1].mean(axis=1)
    valid=(x[:,0]<=target)&(target<=x[:,-1])&(np.diff(x,axis=1)>0).all(axis=1)
    left=(target>x[:,1]).astype(int)
    k=np.arange(len(target))
    frac=(np.sqrt(target)-np.sqrt(x[k,left]))/(np.sqrt(x[k,left+1])-np.sqrt(x[k,left]))
    aligned=y[k,left]+frac*(y[k,left+1]-y[k,left])
    return np.where(valid,aligned-ref[indices,0].mean(axis=1),np.nan)

def summarize():
    lines=['# Output-head input geometry','','Head-only finite adaptive update, same frozen backbone. Differences below are complete A objective gains at the reference Grafting KL on held questions.','','|State|Rule|Step length / Graft|A/C error multiplier|Difference at matched KL|95% paired interval|','|---|---|---:|---:|---:|---|']
    full={}
    for t in (1,26):
        r=json.loads((HERE/f'step{t}.json').read_text())
        arms=r['scores']; ref=np.array(arms['graft']['1.0'])
        n=len(ref)
        indices=np.vstack([np.arange(n),np.random.default_rng(42).integers(n,size=(10000,n))])
        out={}
        for name,s in arms.items():
            curve=np.array([s[str(k)] for k in (.5,1.,2.)])
            d=compare(curve,ref,indices)
            supported=np.isfinite(d[1:])
            # Require coverage on at least 95% of resamples before reporting an interval.
            ci=np.quantile(d[1:][supported],[.025,.975]).tolist() if supported.mean()>=.95 else None
            value=float(d[0]) if np.isfinite(d[0]) else None
            out[name]=dict(difference=value,interval=ci,resample_coverage=float(supported.mean()),mean_gain_kl=curve.mean(1).tolist())
            if name in r['stats']:
                st=r['stats'][name]
                lines.append(f"|{t}|{name}|{st['length_ratio']:.5f}|{st['relative_error_amplification']:.5f}|{value}|{ci}|")
        for name,check in r['exact_at_graft_kl'].items():
            if check is not None:
                paired=np.asarray(check['gain_kl'])[:,0]-ref[:,0]
                out[name]['exact_difference']=float(paired.mean())
                out[name]['exact_scale']=check['scale']
                lines.append(f"|{t}|{name} exact KL check| | |{paired.mean():+.8g}| |")
        full[str(t)]=out
    lines+=['','Within a single head the length-matched Grafting controls lie exactly on the same continuous ray as Grafting. Their apparent matched-KL differences quantify grid interpolation error. Treat differences comparable with this control as unresolved. The A/C stress test uses the shared 4096-position subset; the treatment uses the native full-donor moments. Intervals condition on the selected head, donor sample, checkpoints and prefixes.']
    (HERE/'results.json').write_text(json.dumps(full,indent=2,allow_nan=False))
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':summarize()

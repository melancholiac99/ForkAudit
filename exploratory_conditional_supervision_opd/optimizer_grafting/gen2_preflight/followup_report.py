"""Report forward and reverse time transfers conditional on fixed fusion."""
import json
import numpy as np
from report import HERE,read


def report():
    out={}
    lines=['# Fixed-fusion budget factorial','',
           'Follow-up specified after the two post-25 forks had been inspected and before step-11 scores. All arms use the same finite parameter budget.','',
           '|Evaluation|Fixed + temporal transfer|Difference to fixed [95% paired interval]|Difference to Graft|Forward minus reverse|',
           '|---|---:|---:|---:|---:|']
    for tag in ('10','25','long'):
        rec=read(f'factor-{tag}.json')
        original=read(f'finite-{tag}.json')
        assert rec['qids']==original['qids']
        banks=[('calibration',np.arange(32)),('diagnostic',np.arange(32,64))]
        if tag=='long':
            banks.extend([('current primary',np.arange(80,96)),('current secondary',np.arange(64,80))])
        for label,ids in banks:
            key=tag+' '+label
            a,b,c=[np.array(rec['arms'][k])[ids] for k in ('fixed_time_plus','fixed_time_minus','fixed')]
            g=np.array(original['arms']['graft']['gains'])[ids]
            t=np.array(original['arms']['time_plus']['gains'])[ids]
            draws=np.random.default_rng(42).integers(len(ids),size=(10000,len(ids)))
            effects={k:[v.mean(),*np.quantile(v[draws].mean(1),[.025,.975])] for k,v in
                     [('vs_fixed',a-c),('vs_graft',a-g),('vs_reverse',a-b),('interaction',(a-c)-(t-g))]}
            out[key]=dict(mean=a.mean(),reverse=b.mean(),effects=effects)
            diff,lo,hi=effects['vs_fixed']
            lines.append(f"|{key}|{a.mean():.7f}|{diff:+.7f} [{lo:+.7f}, {hi:+.7f}]|{(a-g).mean():+.7f}|{(a-b).mean():+.7f}|")
    (HERE/'factor_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    (HERE/'FACTOR_REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':report()

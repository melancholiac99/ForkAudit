"""Paired comparisons with linearized correction for the unlabeled dose choice."""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
def report():
    results={}
    lines=['# Matched-KL output-head follow-up','',
           'Frozen complete-A objective gain on 32 questions per panel. The same held-question sets are used at both checkpoints. All methods within each panel match the actual full-vocabulary forward KL of the 1x Grafting update. Relative gains are percentages of Grafting objective improvement.','','|Update|Panel|Method|Dose|Parameter length / Graft|Relative gain|Absolute difference [95% paired interval]|',
           '|---|---|---|---:|---:|---:|---|']
    for t in (1,26):
        raw=json.loads((HERE/f'comparison{t}.json').read_text())
        results[str(t)]={'geometry':raw['geometry']}
        for label,panel in raw['panels'].items():
            arms=panel['arms']
            population={k:np.array(v['observations']) for k,v in arms.items()}
            ref=population['graft']
            n=len(ref)
            draws=np.random.default_rng(42).integers(n,size=(10000,n))
            adjusted={}
            summary={}
            for k,v in population.items():
                assert abs(v[:,1].mean()-ref[:,1].mean())<=max(1e-13,1.01e-6*ref[:,1].mean())
                # Refit to the same resampled Graft KL, to first order.
                correction=np.zeros(n) if k=='graft' else (v[:,2].mean()/v[:,3].mean())*(ref[:,1]-v[:,1])
                adjusted[k]=v[:,0]+correction-correction.mean()
                delta=adjusted[k]-ref[:,0]
                avg=delta.mean()
                lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
                rel=avg/ref[:,0].mean()
                summary[k]=dict(gain=v[:,0].mean(),relative_gain=rel,difference=avg,interval=[lo,hi])
                if label=='independent':
                    frozen=np.asarray(arms[k]['original_scale_observations'])
                    summary[k]['transferred_scale_kl_ratio']=frozen[:,1].mean()/ref[:,1].mean()
                    summary[k]['transferred_scale_gain_difference']=frozen[:,0].mean()-ref[:,0].mean()
                lines.append(f"|{t}|{label}|{k}|{arms[k]['scale']:.5f}|{arms[k]['parameter_length_ratio']:.4f}|{rel:+.2%}|{avg:+.8f} [{lo:+.8f}, {hi:+.8f}]|")
            def contrast(lhs,rhs):
                v=adjusted[lhs]-adjusted[rhs]
                return [v.mean(),*np.quantile(v[draws].mean(1),[.025,.975])]
            summary['rank1_minus_cap3']=contrast('rank1','cap3')
            summary['rank1_minus_full']=contrast('rank1','full')
            retained=(adjusted['rank1']-ref[:,0])-.8*(adjusted['cap3']-ref[:,0])
            summary['rank1_gain_minus_80pct_cap3_gain']=[retained.mean(),*np.quantile(retained[draws].mean(1),[.025,.975])]
            cap_gain=summary['cap3']['difference']
            summary['rank_retention']=summary['rank1']['difference']/cap_gain if cap_gain>0 else None
            results[str(t)][label]=summary
    passes=all(results[str(t)]['independent']['rank1']['interval'][0]>0 and
               (results[str(t)]['independent']['rank_retention'] or 0)>=.8 for t in (1,26))
    results['rank1_screen_passed']=passes
    lines+=['',f'Prospective rank-one gate passed: {passes}.','',
            'Intervals resample whole questions with a first-order adjustment for the common KL target, conditional on this one trajectory and donor Gram. Transferred-dose results in results.json apply the original panel scale to new prompts without recalibration. A rank-one correction here uses the exact leading eigenvector; production savings and online subspace tracking were not measured.']
    (HERE/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':report()

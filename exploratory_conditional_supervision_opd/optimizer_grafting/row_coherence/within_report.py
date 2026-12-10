"""Paired finite differences for all four within-row factorial cells."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def main():
    output={}
    for step in [1,25,26]:
        raw=json.loads((HERE/f'within{step}.json').read_text())
        ref=json.loads((HERE/('finite1.json' if step==1 else 'finite.json')).read_text())
        if step==25:
            a=json.loads((HERE.parent/'head_structure/finite25.json').read_text())
            ref=dict(qids=a['qids'],arms={k:dict(gains=a['arms'][v]) for k,v in [('graft','graft'),('adam','adam_head')]})
        assert raw['qids']==ref['qids']
        for name,ids in ([('Base' if step==1 else '25',range(32))] if step in (1,25) else [('26 primary',range(16,32)),('26 sensitivity',range(16))]):
            arms={k:np.asarray(v)[ids] for k,v in raw['arms'].items()}
            h=json.loads((HERE.parent/'amplitude_permutation/finite1.json').read_text())
            groups=[[raw['qids'].index(q) for q in fold] for fold in h['folds']] if step in (1,25) else [range(len(ids))]
            rng=np.random.default_rng(42)
            draws=np.concatenate([rng.choice(f,(10000,len(f))) for f in groups],axis=1)
            aa,ag,ga,gg=[arms[k] for k in ('A_A','A_G','G_A','G_G')]
            # Two orderings of the two replacements, averaged symmetrically.
            effects=dict(within_gap=gg-aa,shape_at_A_order=ga-aa,order_at_A_shape=ag-aa,
                         order_at_G_shape=gg-ga,shape_at_G_order=gg-ag,interaction=gg-ga-ag+aa,
                         shape_symmetric=((ga-aa)+(gg-ag))*.5,order_symmetric=((ag-aa)+(gg-ga))*.5,
                         original_minus_random=gg-arms['G_random'])
            np.testing.assert_allclose(effects['within_gap'],effects['shape_symmetric']+effects['order_symmetric'])
            head_gap=ref['arms']['graft']['gains']
            adam=ref['arms']['adam']['gains']
            total=np.mean((np.array(head_gap)-adam)[ids])
            output[name]=dict(means={k:v.mean() for k,v in arms.items()},total_head_gap=total,
                              effects={k:[v.mean(),*np.quantile(v[draws].mean(1),[.025,.975])] for k,v in effects.items()})
    (HERE/'within_results.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    lines=['# Within-row factorial contrasts','',
           'All arms have identical adaptive token-row lengths and coordinate signs. In X_Y, X supplies the sorted amplitude values and Y supplies the assignment of their ranks to hidden features. A denotes Adam and G denotes Grafting. The final random arm permutes nonzero feature ranks within each token. The units are equal-weight held-question objective gain.','',
           '|Finite outcome or paired difference [95% interval]|Base|25|26 primary|26 sensitivity|','|---|---:|---:|---:|---:|']
    for k in output['Base']['means']:
        lines.append('|'+k+'|'+'|'.join(f'{v["means"][k]:.8f}' for v in output.values())+'|')
    for k in output['Base']['effects']:
        cells=[]
        for v in output.values():
            p,lo,hi=v['effects'][k]
            cells.append(f'{p:+.8f} [{lo:+.8f}, {hi:+.8f}]')
        lines.append('|'+k+'|'+'|'.join(cells)+'|')
    (HERE/'WITHIN_REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()

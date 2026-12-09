"""Paired test contrasts conditional on the frozen source directions and calibration."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def analyze(stage):
    meta=json.loads((HERE/f'{stage}_test.json').read_text())
    calibration=json.loads((HERE/f'{stage}_calibration.json').read_text())
    selection=calibration['selection']
    test={k:np.array(r['values']) for k,r in meta['test'].items()}
    draws=np.random.default_rng(42).integers(0,24,(10000,24))
    assert all(v.shape==(24,3) and np.isfinite(v).all() for v in test.values())
    ref=calibration['reference']
    refmean=test[ref].mean(0)
    reference_positive=bool((refmean[1:]>0).all())
    def summarize(name,x):
        delta=test['PC'][:,0]-x[:,0]
        limits=np.quantile(delta[draws].mean(1),[.025,.975])
        mean=x.mean(0)
        assert abs(meta['test'][name]['path']-
                   {'PC':1,'PO':1,'AC':1,'AA':1,'virtual':1,'fullPC':1.5,'fullPO':1.5}.get(name,meta['test'][name]['path']/.03580513411432603)*.03580513411432603)<1e-5
        return dict(mean=mean.tolist(), paired_pc=[delta.mean(),*limits], net=meta['test'][name]['net'],
                    path=meta['test'][name]['path'],retains=bool(reference_positive and np.all(mean[1:]>=refmean[1:]*[.95,.90])))
    table={n:summarize(n,x) for n,x in test.items()}
    tuned=selection['A']['eligible']
    controls=['C/1.0','AC','AA']+([tuned] if tuned else [])
    return dict(arms=table,reference=ref,reference_positive=reference_positive,selection=selection,
                passes=bool(tuned and table['PC']['retains'] and all(table[k]['paired_pc'][1]>0 for k in controls)),
                pair_counts=[min(meta['eligibility'][24:]),sum(meta['eligibility'][24:]),max(meta['eligibility'][24:])])


if __name__=='__main__':
    out={s:analyze(s) for s in ('Base','A25')}
    (HERE/'summary.json').write_text(json.dumps(out,indent=2))
    for stage,r in out.items():
        print(stage,'calibration',r['selection'],'ref',r['reference'],'passes',r['passes'])
        for n,x in r['arms'].items():
            print(n,*(round(v,7) for v in x['mean']+x['paired_pc']),x['retains'])

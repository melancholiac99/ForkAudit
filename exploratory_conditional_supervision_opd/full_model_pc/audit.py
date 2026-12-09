"""Verify frozen split, parameter budgets, selection and source checkpoint lineage."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
S0=.03580513411432603


def read(file):
    return json.loads((HERE/file).read_text())


def main():
    manifest=read('../../exploratory_short_prefix_opd/checkpoint_manifest.json')['model_shards']['25']
    hashes={name:digest for digest,name in
            (line.split('  ',1) for line in (HERE/'inputs.sha256').read_text().splitlines())}
    assert all(hashes[name]==digest for name,digest in manifest.items())
    outputs={}
    blocks=read('../predictor_corrector_preflight/results.json')['blocks']
    for stage in ('Base','A25'):
        rows=read(stage+'_prompts.json')
        assert len(rows)==len({r['id'] for r in rows})==len({tuple(r['prompt']) for r in rows})==48
        assert all(len(r['tokens'])==24 and len(r['prompt'])<=192 and f"q{r['id']}" not in blocks for r in rows)
        for r in rows:
            assert hashlib.sha256(np.asarray(r['prompt'],dtype='<i4').tobytes()).hexdigest()==r['sha']
        report=read(stage+'_test.json')
        cal=read(stage+'_calibration.json')
        assert len(report['eligibility'])==48 and min(report['eligibility'])>0
        budgets={'PC':1,'AC':1,'AA':1,'virtual':1,'fullPC':1.5,'fullPO':1.5,'PO':1,'halfA':.5,'halfP':.5,'P':1,'zero':0}
        for name,entry in report['test'].items():
            scale=budgets.get(name,float(name.split('/')[1]) if '/' in name else 1.)
            assert abs(entry['path']-S0*scale)<1e-5 and entry['net']<=entry['path']+1e-6
            assert np.isfinite(entry['values']).all() and len(entry['values'])==24
            assert abs(cal['cal'][name]['net']-entry['net'])<1e-7
        for label in ('A','C'):
            grid=['zero']+[f'{label}/{s}' for s in (.125,.25,.5,1.,1.5,2.)]
            scores={k:np.mean(cal['cal'][k]['values'],axis=0) for k in grid}
            floor=np.mean(cal['cal'][cal['reference']]['values'],axis=0)[1:]*[.95,.90]
            allowed=[k for k in grid if np.all(scores[k][1:]>=floor)]
            check=cal['selection'][label]
            assert check['free']==max(grid,key=lambda k:scores[k][0])
            assert check['eligible']==(max(allowed,key=lambda k:scores[k][0]) if allowed else None)
        net=read(stage+'_net.json')
        work=read(stage+'_work.json')
        assert all(abs(x['norm']/report['test']['PC']['net']-1)<2e-4 for x in net.values())
        expected_tokens=sum(len(r['prompt'])+23 for r in rows[:8]*2+rows[8:16])
        assert all(x['tokens']==expected_tokens and x['question_backwards']==24 and
                   abs(x['path']-S0)<1e-5 and len(x['values'])==24 for x in work.values())
        assert np.max(np.abs(report['test']['zero']['values']))<1e-4
        assert report['parameters']>1_500_000_000 and 0<report['cosine']<=1.00001
        outputs[stage]=dict(parameters=report['parameters'],predictor_cosine=report['cosine'],
            test_questions=[r['id'] for r in rows[24:]],
            question_groups=[sum(len(r['prompt'])+23 for r in rows[i:j]) for i,j in [(0,8),(8,16),(16,24),(24,48)]],
            max_path_error=max(abs(report['test'][k]['path']-v*S0) for k,v in budgets.items()))
    assert outputs['Base']['test_questions']==outputs['A25']['test_questions']
    (HERE/'audit.json').write_text(json.dumps(outputs,indent=2))


if __name__=='__main__':
    main()

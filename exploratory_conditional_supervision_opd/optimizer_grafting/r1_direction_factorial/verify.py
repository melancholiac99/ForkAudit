"""Independently check question pairing, candidate radii, CI inputs and Base identities."""
import hashlib
import json
from pathlib import Path
import numpy as np

p=Path(__file__).resolve().parent
src=p.parent/'block_transfer/step25-fixed.json'
folds=[f['source'] for f in json.loads(src.read_text())['folds']]
assert all(len(set(f))==16 for f in folds) and set(folds[0]).isdisjoint(folds[1])
metrics={}
for step in (0,10,25):
    x=json.loads((p/f'step{step}.json').read_text())
    assert x['step']==step and [f['source_questions'] for f in x['folds']]==folds
    methods=['sgd','momentum','precond_grad','adam']
    lengths=[]
    totals=np.zeros(4)
    norms=[];moves=[];base_error=[]
    for i,f in enumerate(x['folds']):
        assert [r['question'] for r in f['rows']]==folds[1-i]
        lengths.extend(r['tokens'] for r in f['rows'])
        values=np.array([[r[m] for m in methods] for r in f['rows']])
        assert np.isfinite(values).all()
        totals+=values.sum(0)
        ds=f['diagnostics']
        for m in methods:
            d=ds[m]
            assert -1<=d['held_gradient_cosine']<=1
            assert d['max_tensor_adaptive_norm_error'] < 2e-6
            assert abs(d['adaptive_radius']/ds['adam']['adaptive_radius']-1)<2e-6
            norms.append(d['max_tensor_adaptive_norm_error'])
            moves.append(d['move'])
        if step==0:
            base_error.append(np.max(np.abs(values[:,[0,2]]-values[:,[1,3]])/np.array(lengths[-16:])[:,None]))
    assert lengths==[64]*32
    np.testing.assert_allclose(totals/sum(lengths),[x['summary']['gains'][m] for m in methods])
    metrics[str(step)]={'max_tensor_norm_relative_error':max(norms),'realized_move_range':[min(moves),max(moves)]}
    if base_error:
        assert max(base_error)<=2e-5
        metrics['0']['max_base_pair_per_token_difference']=float(max(base_error))
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
manifest={'reference_commit':'b6cabb9f43e5556616b02acae253c7f3d756f2f5',
          'folds_sha256':sha(src),'panel_sha256':json.loads((p.parent/'fusion/panel.json').read_text())['source_sha256'],
          'checks':metrics,'missing':{'AdamW@10':'save_freq=25; no checkpoint','AdamW@25':'four model shards; optimizer shards not saved at step 25'}}
(p/'verification.json').write_text(json.dumps(manifest,indent=2)+'\n')

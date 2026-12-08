"""Independent CPU checks of fixed-checkpoint contrasts and F directional response."""
import hashlib
import json
import numpy as np
import torch
import transformers
from verify import verify
from packets import HERE,HIGH,readcsv


def main():
    base=np.load(HIGH/'candidate_scores.npz')
    ck=np.load(HERE/'checkpoint_C.npz')
    state=ck['state']
    ids=base['ids'][state]
    meta=base['meta'][state]
    names=json.loads((HIGH/'results.json').read_text())['questions']
    lut={(names[q],s,d):i for i,(q,s,d,_) in enumerate(meta)}
    rows=readcsv(HIGH/'matches_5pct.csv')
    def changes(z):
        changes=[]
        for row in rows:
            k=lut[row['qid'],int(row['archive']),int(row['depth'])]
            left,right=[np.flatnonzero(ids[k]==int(row[t])).item() for t in ('lo','hi')]
            changes.append(float(z[k,left])-float(z[k,right])-float(row['base_gap']))
        return np.array(changes).reshape(-1,2)
    results=json.loads((HERE/'checkpoints.json').read_text())
    local=json.loads((HERE/'distortion.json').read_text())['strata']
    ins=np.load(HERE/'local_distortion.npz')
    ua,uc,ug=[ins[k] for k in ('signed_A','signed_C','signed_G')]
    masks={'C_target_correct_0':np.all(ins['C_target_oriented_gap']<0,axis=1),
           'C_local_support_0':np.all((ua>0)&(uc<0),axis=1),
           'C_local_strong_0':np.all((ua>0)&(uc < -1e-6)&(-uc>=.1*ua),axis=1),
           'G_local_support_0':np.mean(np.all((ua>0)&(ug<0),axis=2),axis=0)}
    for arm in 'CGR':
        ck=np.load(HERE/f'checkpoint_{arm}.npz')
        np.testing.assert_array_equal(ck['state'],state)
        d=changes(ck['pairs']);correct=(d[:,0]>0)&(d[:,1]<0)
        np.testing.assert_allclose(correct.mean(),results['all']['arms'][arm]['strict']['value'])
        for k,mask in masks.items():
            ref=local[k]
            np.testing.assert_allclose(mask.sum(),ref['sum_weights'])
            np.testing.assert_allclose(np.average(correct,weights=mask),ref['arms'][arm]['strict']['value'])
    receipts=[json.loads((HERE/f'{k}_checks.json').read_text()) for k in ('F0','F1','A0','A1')]
    checked=[HIGH/'candidate_scores.npz',HIGH/'matches_5pct.csv',HIGH/'local_support/per_match.csv',
             *sorted(HERE.glob('*.npz')),*sorted(HERE.glob('*.py')),HERE/'PROTOCOL.md',HERE/'CHECKPOINT_PROTOCOL.md']
    out=dict(F_direction=verify('F'),CGR_checkpoints='verified',torch=torch.__version__,transformers=transformers.__version__,
       max_finite_difference_error=max(v['checks'][step] for v in receipts for step in ('0.001','0.0005')),
       max_additivity_error=max(v['checks'].get(k,0) for v in receipts for k in ('additivity_pairs','additivity_residual')),
       jvp_process_seconds=sum(v['seconds'] for v in receipts),peak_jvp_bytes=max(v['peak_bytes'] for v in receipts),
       sha256={str(p.relative_to(HERE.parents[2])):hashlib.sha256(p.read_bytes()).hexdigest() for p in checked})
    (HERE/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()

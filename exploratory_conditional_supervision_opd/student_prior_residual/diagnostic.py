import hashlib
import json
import statistics
import time
from pathlib import Path
import torch
from reference_metrics import attach as verify_batch, before, logits, finish, FIRST
from residual_objective import estimate,log_remaining,sample_rows


def attach(batch, original, directory):
    result=verify_batch(batch,original,directory)
    batch.batch['residual_reference_lp']=batch.batch['teacher_on_student_log_probs']
    return result


def drive(worker,batch,directory):
    run=Path(directory)
    original=batch.batch['advantages']
    valid=batch.batch['response_mask'].bool()
    s=batch.batch['student_top_k_log_probs'][valid]
    t=batch.batch.pop('residual_reference_lp')[valid]
    w=(s-s.logsumexp(-1,keepdim=True)).exp()
    anchor=original[valid][:,:2].clone()
    teacher_rest=batch.batch['teacher_other_lp'][valid]
    student_rest=batch.batch['student_other_lp'][valid]
    lq,q_bad=log_remaining(t[:,:2],teacher_rest)
    lp,p_bad=log_remaining(s[:,:2],student_rest)
    c=lq-lp
    sizes=dict(positions=len(s),teacher_fallback=int(q_bad.sum()),student_fallback=int(p_bad.sum()),
               max_log_completion_vs_masked=float((c-(teacher_rest.double()-student_rest.double())).abs().max()),
               dense_full16_teacher_bytes=t.numel()*t.element_size(),dense_complement_bytes=teacher_rest.numel()*teacher_rest.element_size(),
               four_teacher_entry_bytes=len(t)*4*t.element_size(),conditional_scalar_bytes=int(q_bad.sum())*teacher_rest.element_size())
    (run/'mass.json').write_text(json.dumps(sizes))
    batch.meta_info['once_arm']='A'
    out=worker.update_actor(batch)
    raw=run/'raw.jsonl'
    reference=json.loads(raw.read_text().splitlines()[0])
    expected=json.loads((run/'reference.json').read_text())
    for k in expected:
        assert abs(reference[k]['energy']/expected[k]-1)<.002
    def replicate(seed):
        ix=sample_rows(len(s),seed).to(s.device)
        teacher_selected=t.gather(1,ix)
        observed=w.gather(1,ix)*(teacher_selected-s.gather(1,ix))
        torch.testing.assert_close(observed,original[valid].gather(1,ix),rtol=1e-6,atol=1e-7)
        assert (ix[:,0]!=ix[:,1]).all()
        with (run/'mask.jsonl').open('a') as f:
            print(json.dumps(dict(seed=seed,sha256=hashlib.sha256(ix.cpu().numpy().tobytes()).hexdigest())),file=f)
        for name in ('I-Anchor','Residual'):
            start=time.perf_counter()
            adv=estimate(anchor,observed,ix,w,c,name=='Residual')
            assert torch.equal(anchor,adv[:,:2])
            values=torch.zeros_like(original)
            values[valid]=adv
            batch.batch['advantages']=values
            batch.meta_info['once_arm']=f'{name}:{seed}'
            with (run/'cost.jsonl').open('a') as f:
                print(json.dumps(dict(seed=seed,arm=name,build_seconds=time.perf_counter()-start)),file=f)
            output=worker.update_actor(batch)
        return output
    for seed in range(FIRST,FIRST+8):
        out=replicate(seed)
    rows=[json.loads(l) for l in raw.read_text().splitlines()[1:]]
    x,y=([r['gradient']['nmse'] for r in rows if r['label'].startswith(a+':')] for a in ('I-Anchor','Residual'))
    if statistics.stdev([a-b for a,b in zip(x,y,strict=True)])/len(x)**.5 > .05*statistics.mean(x):
        for seed in range(FIRST+8,FIRST+16):
            out=replicate(seed)
    return out

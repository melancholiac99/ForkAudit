import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import torch
from objective import basis_rows, moments, reconstruct, uniform_head
from directions import entropy_terms, noise

ARMS=('A','C','G','E')
TABLE='/mnt/data3/ForkAudit/teacher-shift-subspace/audit_Gaussian_11.pt'


@torch.no_grad()
def solve(path):
    ids,student,teacher=torch.load(path)
    basis=torch.load(TABLE,map_location='cuda')
    gen=torch.Generator(device='cuda').manual_seed(20261208)
    result={k:[] for k in ARMS[1:]}
    for i in range(0,len(ids),4096):
        sl=slice(i,i+4096)
        lp,t=student[sl].cuda().double(),teacher[sl].cuda().double()
        s,q=lp.log_softmax(-1),t.log_softmax(-1)
        w=lp[:,:16].softmax(-1)
        a=w*(t[:,:16]-lp[:,:16])
        b=basis_rows(basis,ids[sl].cuda(),8)
        fit=reconstruct(uniform_head(s),b,moments(b,q))[0]
        c=w*(fit[:,:16]-lp[:,:16])
        g=noise(a,c,s,gen)[0]
        e=c-w*entropy_terms(lp)[1]
        for key,value in zip(ARMS[1:],(c,g,e)):
            assert value.isfinite().all()
            result[key].append(value.float().cpu())
    torch.save({k:torch.cat(v) for k,v in result.items()},path)


def attach(batch, original, run):
    mask=batch.batch['response_mask'].bool().cpu()
    def get(k): return batch.batch[k].detach().cpu()[mask]
    ids=get('student_top_k_ids')
    s,t=get('student_top_k_log_probs'),get('teacher_on_student_log_probs')
    torch.testing.assert_close(original.cpu()[mask],s.softmax(-1)*(t-s),rtol=2e-5,atol=2e-5)
    s=torch.cat((s,get('student_other_lp')[:,None]),-1)
    t=torch.cat((t,get('teacher_other_lp')[:,None]),-1)
    evidence={k:hashlib.sha256(batch.batch[k].contiguous().cpu().numpy().tobytes()).hexdigest()
              for k in ('input_ids','response_mask','student_top_k_ids','student_top_k_log_probs','teacher_on_student_log_probs')}
    evidence.update(states=int(mask.sum()),trajectories=len(mask))
    Path(run,'batch.json').write_text(json.dumps(evidence,indent=2))
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
        path=Path(tmp)/'scores.pt'
        torch.save((ids,s,t),path)
        subprocess.run([sys.executable,__file__,str(path)],check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'))
        for key,vals in torch.load(path).items():
            full=torch.zeros_like(original)
            full[mask.to(full.device)]=vals.to(full)
            batch.batch['once_'+key]=full
    return original


def drive(worker,batch):
    original=batch.batch['advantages']
    for arm in ARMS:
        batch.batch['advantages']=original if arm=='A' else batch.batch['once_'+arm]
        batch.meta_info['once_arm']=arm
        out=worker.update_actor(batch)
    return out


if __name__=='__main__':
    solve(Path(sys.argv[1]))

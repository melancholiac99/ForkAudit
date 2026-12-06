"""Exchange supervision after native scoring, before native ratio loss."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch
from directions import components, entropy_terms, noise, breaking
from objective import basis_rows, uniform_head, moments, reconstruct, head_reconstruction, advantage

TABLE = '/mnt/data3/ForkAudit/teacher-shift-subspace/audit_Gaussian_11.pt'


@torch.no_grad()
def solve_batch(data, arm, k, step):
    device='cuda'
    ids,student,teacher=(x.to(device) for x in data)
    table=torch.load(TABLE,map_location=device)
    gen=torch.Generator(device=device).manual_seed(20261207+step)
    parts=[]
    norm=[0.,0.]
    for i in range(0,len(ids),4096):
        sl=slice(i,i+4096)
        lp,t=student[sl].double(),teacher[sl].double()
        s,q=lp.log_softmax(-1),t.log_softmax(-1)
        w=lp[:,:16].softmax(-1)
        _,hc=entropy_terms(lp)
        a=w*(t[:,:16]-lp[:,:16])
        if arm=='Entropy':
            result=w*hc
        else:
            rows=basis_rows(table,ids[sl],k)
            fit,_,_=reconstruct(uniform_head(s),rows,moments(rows,q))
            c=w*(fit[:,:16]-lp[:,:16])
            if arm=='E':
                result=c-w*hc
                torch.testing.assert_close(result.sum(-1),c.sum(-1),atol=1e-10,rtol=1e-10)
            elif arm=='G':
                result=noise(a,c,s,gen)[0]
            elif arm=='F':
                perturbed=breaking(s,q,fit,s[:,16:].exp(),gen)
                result=w*(perturbed[:,:16]-lp[:,:16])
            else:
                raise ValueError(arm)
        if not result.isfinite().all():
            raise ValueError('nonfinite advantage')
        norm[0]+=(a.square().sum()).item()
        norm[1]+=(result.square().sum()).item()
        parts.append(result.float().cpu())
    return torch.cat(parts),dict(states=len(ids),advantage_norm_ratio=(norm[1]/norm[0])**.5)


def apply(batch, original, step, arm, run):
    mask = batch.batch['response_mask'].bool().cpu()
    def select(name):
        return batch.batch[name].detach().cpu()[mask]
    ids = select('student_top_k_ids')
    s, t = select('student_top_k_log_probs'),select('teacher_on_student_log_probs')
    torch.testing.assert_close(original.detach().cpu()[mask],s.softmax(-1)*(t-s),atol=2e-5,rtol=2e-5)
    s = torch.cat((s,select('student_other_lp').unsqueeze(-1)),-1)
    t = torch.cat((t,select('teacher_other_lp').unsqueeze(-1)),-1)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
        path = Path(tmp)/'batch.pt'
        torch.save((ids,s,t),path)
        subprocess.run([sys.executable,__file__,str(path),arm,str(step)],check=True,
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1'))
        out, metrics = torch.load(path)
    metrics.update(step=step, seconds=time.perf_counter()-start)
    with (Path(run)/'feedback.jsonl').open('a') as f:
        f.write(json.dumps(metrics,allow_nan=False)+'\n')
    result = original.detach().clone()
    result[mask.to(result.device)] = out.to(result)
    return result


if __name__=='__main__':
    path, arm, step = sys.argv[1:]
    torch.save(solve_batch(torch.load(path),arm,8,int(step)),path)

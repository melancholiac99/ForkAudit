"""Exchange supervision after native scoring, before native ratio loss."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch
from objective import basis_rows, uniform_head, moments, reconstruct, head_reconstruction, advantage

TABLE = '/mnt/data3/ForkAudit/teacher-shift-subspace/audit_Gaussian_11.pt'


@torch.no_grad()
def solve_batch(data, arm, k):
    device = 'cuda'
    ids, student, teacher = (x.to(device) for x in data)
    table = torch.load(TABLE,map_location=device)
    parts = []
    sums = torch.zeros(6,device=device,dtype=torch.double)
    failed = 0
    worst = 0.
    for sel in range(0,len(ids),4096):
        sl = slice(sel,sel+4096)
        lp, lq = student[sl].double(), teacher[sl].double()
        # The score columns already contain native full-vocabulary log probabilities.
        # Remove roundoff in the 17-event normalization for the dual only.
        s, t = lp.log_softmax(-1), lq.log_softmax(-1)
        if arm == 'D':
            fit = head_reconstruction(s,lq[:,:k],t[:,k:].logsumexp(-1,keepdim=True))
        else:
            b = basis_rows(table,ids[sl],k)
            fit, residual, _ = reconstruct(s if arm=='B' else uniform_head(s),b,moments(b,t))
            failed += (residual>2e-13).sum().item()
            worst = max(worst,residual.max().item())
        w = lp[:,:16].softmax(-1)
        d0 = lq[:,:16]-lp[:,:16]
        d = fit[:,:16]-lp[:,:16]
        a = w*d
        if not a.isfinite().all():
            raise ValueError('nonfinite reconstructed advantage')
        parts.append(a.float().cpu())
        sums += torch.stack(((t.exp()*(t-s)).sum(),(t.exp()*(t-fit)).sum(),
                            (w*d0.square()).sum(),(w*d.square()).sum(),
                            (w*(d-d0).square()).sum(),(d-d0).abs().sum()))
    base, final, power, approx, error, abs_err = sums.tolist()
    return torch.cat(parts), dict(states=len(ids), base_kl=base/len(ids),fit_kl=final/len(ids),
        recovery=1-final/base,relative_weighted_rmse=(error/power)**.5,feedback_rms_ratio=(approx/power)**.5,
        mean_abs_logratio_error=abs_err/(16*len(ids)), above_moment_tolerance=failed,max_residual=worst)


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
        subprocess.run([sys.executable,__file__,str(path),arm],check=True,
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1'))
        out, metrics = torch.load(path)
    metrics.update(step=step, seconds=time.perf_counter()-start)
    with (Path(run)/'feedback.jsonl').open('a') as f:
        f.write(json.dumps(metrics,allow_nan=False)+'\n')
    result = original.detach().clone()
    result[mask.to(result.device)] = out.to(result)
    return result


if __name__=='__main__':
    path, arm = sys.argv[1:]
    torch.save(solve_batch(torch.load(path),arm,8),path)

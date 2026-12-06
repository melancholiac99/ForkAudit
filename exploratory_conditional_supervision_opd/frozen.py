import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from objective import events, uniform_head, basis_rows, reconstruct, moments, head_reconstruction, advantage

ROOT = Path('/mnt/data3/ForkAudit/fork-branched-opd')
HERE = Path(__file__).resolve().parent
TABLE = Path('/mnt/data3/ForkAudit/teacher-shift-subspace/audit_Gaussian_11.pt')


@torch.inference_mode()
def run():
    start = time.perf_counter()
    rows = torch.load(ROOT/'conditional-feedback/diagnostic.pt', map_location='cpu')
    models = [AutoModelForCausalLM.from_pretrained(ROOT/'selfrl-opd'/name,
              torch_dtype=torch.bfloat16, attn_implementation='sdpa').eval().to('cuda') for name in ('student','teacher')]
    pairs = []
    for row in rows:
        y = row['answer'].tolist()
        seq = torch.tensor([row['prompt']+y], device='cuda')
        z, t = [model(seq, use_cache=False, logits_to_keep=len(y)+1).logits[0,:-1].float() for model in models]
        ids = z.topk(16).indices
        pairs.append((events(z,ids),events(t,ids),ids))
    lp,lq,ids = map(torch.cat,zip(*pairs))
    table = torch.load(TABLE,map_location='cuda')
    w = lp[:,:16].softmax(-1)
    orig = lq[:,:16]-lp[:,:16]
    power = (w*orig.square()).sum()
    base = (lq.exp()*(lq-lp)).sum()
    report = dict(states=len(lp), prompts=[r['qid'] for r in rows], base_kl_mean=base.item()/len(lp), cells={})
    for k in (4,8,16):
        b = basis_rows(table,ids,k)
        m = moments(b,lq)
        fits = {}
        for arm in ('B','C','D'):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            if arm=='D':
                fit = head_reconstruction(lp,lq[:,:k],lq[:,k:].logsumexp(-1,keepdim=True))
                residual = torch.zeros_like(lp[:,0])
                iterations = torch.zeros_like(residual)
            else:
                fit,residual,iterations = reconstruct(lp if arm=='B' else uniform_head(lp),b,m)
            torch.cuda.synchronize()
            err = fit[:,:16]-lq[:,:16]
            fits[arm] = fit
            report['cells'][f'{arm}{k}'] = dict(
                seconds=time.perf_counter()-begin, recovery=1-((lq.exp()*(lq-fit)).sum()/base).item(),
                mean_abs_logratio_error=err.abs().mean().item(),
                max_adv_error=(advantage(lp,fit)-advantage(lp,lq)).abs().max().item(),
                relative_weighted_rmse=((w*err.square()).sum()/power).sqrt().item(),
                feedback_rms_ratio=((w*(fit[:,:16]-lp[:,:16]).square()).sum()/power).sqrt().item(),
                converged=(residual<=2e-13).double().mean().item(), max_residual=residual.max().item(),
                max_iterations=iterations.max().item())
        report[f'BC_difference_{k}'] = ((w*(fits['B'][:,:16]-fits['C'][:,:16]).square()).sum()/power).sqrt().item()
    report['wall_seconds'] = time.perf_counter()-start
    (HERE/'frozen.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()

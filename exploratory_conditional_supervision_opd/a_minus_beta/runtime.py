import json
from pathlib import Path
import torch
from functional import components


@torch.no_grad()
def apply(batch,original,step,arm,directory):
    valid=batch.batch['response_mask'].bool()
    src=original[valid]
    lp=batch.batch['student_top_k_log_probs'][valid]
    m,e,r=components(lp,src)
    out=torch.zeros_like(original)
    out[valid]=(src.double()-e).to(src)
    u=out[valid].double()
    m2,e2,r2=components(lp,u)
    for x,y in ((m2,m),(r2,r),(e2,torch.zeros_like(e))):
        torch.testing.assert_close(x,y,rtol=2e-6,atol=2e-6)
    assert out.isfinite().all()
    with (Path(directory)/'feedback.jsonl').open('a') as f:
        print(json.dumps(dict(step=step,positions=len(src),removed_energy=e.square().sum().item(),
                              relative_energy=(src-m).square().sum().item())),file=f)
    return out

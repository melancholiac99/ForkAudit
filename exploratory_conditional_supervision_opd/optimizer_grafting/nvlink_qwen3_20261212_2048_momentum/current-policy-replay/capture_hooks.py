import torch,os,json
from pathlib import Path
from torch import distributed as dist
from qwen_grafting_optimizer import layout
def output():
    return Path(os.environ['OPD_OPTIMIZER_RUN'])
def save_batch(batch,step):
    assert step in (1,2)
    fields=['input_ids','attention_mask','responses','response_mask','student_top_k_ids','student_top_k_log_probs','teacher_on_student_log_probs','advantages']
    d={k:batch.batch[k].detach().cpu().contiguous().clone() for k in fields if k in batch.batch}
    assert len(d['responses'])==64 and d['advantages'].shape==(64,2048,16)
    print('captured',step,list(d),flush=True)
    torch.save(d,output()/f'panel-{step}.pt')
@torch.no_grad()
def step(actor):
    root=output()
    rank=dist.get_rank()
    seq=getattr(actor,'_frozen_batch_count',0)+1
    assert seq in (1,2)
    actor._frozen_batch_count=seq
    params=actor.actor_optimizer.param_groups[0]['params']
    assert len(params)==29 and all(p.grad is not None and p.grad.dtype==torch.float32 for p in params)
    if seq==1:
        rows,_=layout(actor.actor_module,params)
        groups={id(p):[] for p in params}
        for name,p,_,n in rows:groups[id(p)].append([name,n])
        assert list(groups.values())==json.loads((root.parent/'layout.json').read_text())
    snapshots=[p.grad.detach().cpu() for p in params]
    torch.save(snapshots,root/f'grad-{seq}-{rank}.pt')
    # No optimizer call. Both batches sample the same unmodified checkpoint.
    actor.selfrl_move=0.

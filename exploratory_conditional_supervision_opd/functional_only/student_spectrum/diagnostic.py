from pathlib import Path
import hashlib
import torch
import torch.distributed as dist
from measure import before
from historical import attach as verify
from replay import attach as reconstruct
from functional import components

def attach(batch,original,directory):
    verify(batch,original,directory)
    reconstruct(batch,original,directory)
    valid=batch.batch['response_mask'].bool()
    a=original[valid]
    root = Path(directory)
    if root.name == 'opd-student-spectrum-ca':
        c = batch.batch['once_C'][valid]
        delta = c.double() - a.double()
        assert torch.isfinite(delta).all() and delta.shape == (129979, 16)
        torch.save({'A': a.cpu(), 'CA': delta.float().cpu()}, root/'arms.pt')
        keys = ('input_ids', 'attention_mask', 'response_mask', 'student_top_k_ids')
        torch.save({k: batch.batch[k].cpu() for k in keys}, root/'batch.pt')
        return original
    m,e,_=components(batch.batch['student_top_k_log_probs'][valid],a)
    arms=dict(A=a,F=(m+e).to(a),R=(a.double()-e).to(a),M=m.to(a),
              GC=(batch.batch['once_G']-batch.batch['once_C'])[valid],
              EC=(batch.batch['once_E']-batch.batch['once_C'])[valid])
    torch.save({k:v.cpu() for k,v in arms.items()},root/'arms.pt')
    return original

def drive(worker,batch,directory):
    batch.batch['advantages']=torch.ones_like(batch.batch['advantages'])
    batch.meta_info['once_arm']='A'
    return worker.update_actor(batch)

def logits(actor,lp,loss,inputs):
    raw=-torch.autograd.grad(loss,lp,retain_graph=True)[0].detach()/dist.get_world_size()
    if not hasattr(actor,'coeff_rows'):actor.coeff_rows={}
    for seq,mask,coeff in zip(inputs['input_ids'],inputs['response_mask'].bool(),raw,strict=True):
        x=coeff[mask]
        assert x.min()>0 and torch.equal(x,x[0,0].expand_as(x))
        actor.coeff_rows[hashlib.sha256(seq.cpu().numpy().tobytes()).hexdigest()]=x[0,0].item()
def finish(actor,label,directory):
    out=[None]*dist.get_world_size()
    dist.all_gather_object(out,actor.coeff_rows)
    if not dist.get_rank():
        rows={k:v for shard in out for k,v in shard.items()}
        assert len(rows)==64
        torch.save(rows,Path(directory)/'coeff.pt')
    actor.selfrl_move=0.
    return torch.zeros((),device='cuda')

"""Read-only measurements on the actual FSDP1 parameter shards and response mask."""
import torch
import torch.distributed as dist

@torch.no_grad()
def optimizer_step(actor):
    params=[p for group in actor.actor_optimizer.param_groups for p in group['params'] if p.requires_grad]
    previous=[p.detach().cpu().clone() for p in params]
    actor.actor_optimizer.step()
    sq=torch.zeros((),dtype=torch.float64,device=params[0].device)
    for p,old in zip(params,previous):
        for x,y in zip(p.detach().reshape(-1).split(1<<20),old.reshape(-1).split(1<<20)):
            sq+=(x.double()-y.to(x.device,dtype=torch.float64)).square().sum()
    dist.all_reduce(sq)
    actor.selfrl_move=sq.sqrt().item()

def response_metrics(batch,tokenizer):
    ids=batch.batch['responses']
    mask=batch.batch['response_mask'].bool()
    lengths=mask.sum(-1)
    ended=((ids==tokenizer.eos_token_id)&mask).any(-1)
    out={'selfrl/response_tokens':lengths.sum().item(),'selfrl/natural_eos':ended.float().mean().item(),
         'selfrl/cap_without_eos':((~ended)&(lengths==ids.shape[-1])).float().mean().item(),
         'selfrl/length':lengths.float().mean().item()}
    for tag,label in [('<think>','open'),('</think>','close')]:
        ts=tokenizer.encode(tag,add_special_tokens=False)
        if len(ts)!=1: raise ValueError((tag,ts))
        out['selfrl/'+label+'_count']=((ids==ts[0])&mask).sum().item()
    return out

@torch.no_grad()
def score_metrics(batch,scores):
    mask=batch.batch['response_mask'].bool()
    s=batch.batch['student_top_k_log_probs'][mask].float()
    t=batch.batch['teacher_on_student_log_probs'][mask].float()
    raw=-scores[mask].float().sum(-1)
    conditional=(s.softmax(-1)*(s.log_softmax(-1)-t.log_softmax(-1))).sum(-1)
    if not torch.isfinite(raw).all() or not torch.isfinite(conditional).all():
        raise FloatingPointError('Nonfinite teacher/student score')
    return {'distill/reverse_topk_surrogate':raw.mean().item(),
            'distill/reverse_conditional_kl':conditional.mean().item()}

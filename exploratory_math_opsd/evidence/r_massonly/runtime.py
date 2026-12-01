import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from objective import rows, FIELDS


def capture(tr, requests):
    responses=[o for req in requests for o in req.outputs]
    assert all(o.finish_reason in ('stop','length') for o in responses)
    tr.massonly_generation=dict(generated_tokens=sum(len(o.token_ids) for o in responses),
        stop=sum(o.finish_reason=='stop' for o in responses),length=sum(o.finish_reason=='length' for o in responses))


def loss(tr,model,inputs,return_outputs):
    actor=tr.accelerator.unwrap_model(model)
    base=actor.get_base_model()
    head=base.get_output_embeddings()
    assert tr.fixed_teacher and tr.temperature==1.1 and tr.beta==0 and not tr.top_k_loss and not head.weight.requires_grad
    st=inputs['student_prompt_length']
    tt=inputs['teacher_prompt_length']
    valid=inputs['labels'][:,st:]!=-100
    def kw(role):
        return dict(input_ids=inputs[role+'_input_ids'],attention_mask=inputs[role+'_attention_mask'],use_cache=False)
    out=model(**kw('student'),output_hidden_states=True,logits_to_keep=1)
    student=out.hidden_states[-1][:,st-1:-1][valid]
    del out
    with torch.no_grad(),actor.disable_adapter():
        teacher=base.model(**kw('teacher')).last_hidden_state[:,tt-1:-1][valid]
    def block(s,t):
        with torch.no_grad():
            target=head(t).float()
        values,counts,_,_=rows(head(s).float(),target)
        return values.sum(),counts
    total=student.new_zeros((),dtype=torch.float32)
    parts=[]
    for s,t in zip(student.split(32),teacher.split(32)):
        value,stats=checkpoint(block,s,t,use_reentrant=False)
        total=total+value
        parts.append(stats)
    records=torch.cat(parts).cpu().numpy()
    step=tr.state.global_step+1
    rank=os.environ['RANK']
    micro=getattr(tr,'massonly_micro',0)%2
    tr.massonly_micro=micro+1
    directory=Path(tr.args.output_dir)
    np.savez_compressed(directory/f'positions-{step}-{rank}-{micro}.npz',records=records)
    row=dict(step=step,positions=len(records),**tr.massonly_generation)
    with (directory/f'stats-{rank}.jsonl').open('a') as f:
        print(json.dumps(row),file=f)
    if step==1:
        ratios=records[:,FIELDS.index('ratio')][records[:,FIELDS.index('ratio_defined')]>0]
        print('MassOnly initial real microbatch',rank,micro,'positions',len(records),'max_l2_ratio',float(ratios.max()) if len(ratios) else None,flush=True)
    if step==1 and micro==1:
        import torch.distributed as dist
        from review_batch import review
        dist.barrier()
        if dist.get_rank() == 0:
            review(directory, FIELDS)
        dist.barrier()
    value=total/len(student)
    return (value,{'loss':value}) if return_outputs else value

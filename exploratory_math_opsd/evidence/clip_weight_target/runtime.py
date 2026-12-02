import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from objective import objective


def capture(tr, requests):
    responses = [o for req in requests for o in req.outputs]
    assert all(o.finish_reason in ('stop','length') for o in responses)
    tr.generation_summary = dict(generated_tokens=sum(len(o.token_ids) for o in responses),
        stop=sum(o.finish_reason=='stop' for o in responses),length=sum(o.finish_reason=='length' for o in responses))


def loss(tr, model, inputs, return_outputs):
    actor = tr.accelerator.unwrap_model(model)
    base = actor.get_base_model()
    head = base.get_output_embeddings()
    assert tr.fixed_teacher and tr.temperature==1.1 and tr.beta==0 and not tr.top_k_loss and not head.weight.requires_grad
    if tr.state.global_step==0 and os.environ['RANK']=='0' and os.environ['OPSD_ARM']=='R-WeightOnly' and not getattr(tr,'_clip_base_saved',False):
        actor.save_pretrained(Path(tr.args.output_dir)/'initial_adapter',save_embedding_layers=False)
        tr._clip_base_saved=True
    st,tt = (inputs[k+'_prompt_length'] for k in ('student','teacher'))
    valid = inputs['labels'][:,st:] != -100
    def kw(k):
        return dict(input_ids=inputs[k+'_input_ids'],attention_mask=inputs[k+'_attention_mask'],use_cache=False)
    out = model(**kw('student'),output_hidden_states=True,logits_to_keep=1)
    student = out.hidden_states[-1][:,st-1:-1][valid]
    del out
    with torch.no_grad(),actor.disable_adapter():
        teacher = base.model(**kw('teacher')).last_hidden_state[:,tt-1:-1][valid]
    arm = os.environ['OPSD_ARM']
    def block(s,t):
        with torch.no_grad():
            teacher_logits = head(t).float()
        rows,m = objective(head(s).float(),teacher_logits,arm,monitor=True)
        return rows.sum(),m
    total = student.new_zeros((),dtype=torch.float32)
    chunks=[]
    for s,t in zip(student.split(32),teacher.split(32)):
        value,m = checkpoint(block,s,t,use_reentrant=False)
        total=total+value
        chunks.append(m)
    matrix = torch.cat(chunks).cpu().numpy()
    if not np.isfinite(matrix).all() or not torch.isfinite(total):
        raise FloatingPointError('Invalid probability or loss in supervised rows')
    rank=os.environ['RANK']
    step=tr.state.global_step+1
    micro=getattr(tr,'_clip_weight_micro',0)%4
    tr._clip_weight_micro=micro+1
    folder=Path(tr.args.output_dir)
    key=f'{step:03}-{rank}-{micro}'
    np.save(folder/'metrics'/f'{key}.npy',matrix,allow_pickle=False)
    if step<=5 and arm=='R-WeightOnly':
        torch.save({k:v.detach().cpu() if torch.is_tensor(v) else v for k,v in inputs.items()
                    if k in ('labels','student_input_ids','student_attention_mask','teacher_input_ids','teacher_attention_mask',
                             'student_prompt_length','teacher_prompt_length')}, folder/'audit_inputs'/f'{key}.pt')
    with (folder/f'stats-{rank}.jsonl').open('a') as f:
        print(json.dumps(dict(step=step,micro=micro,positions=len(student),loss=total.item()/len(student),
                              **tr.generation_summary)),file=f)
    value=total/len(student)
    return (value,{'loss':value}) if return_outputs else value

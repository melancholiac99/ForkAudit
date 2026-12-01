import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from objective import rows


def capture(tr, requests):
    responses=[o for req in requests for o in req.outputs]
    assert all(o.finish_reason in ('stop','length') for o in responses)
    tr.generation_summary=dict(generated_tokens=sum(len(o.token_ids) for o in responses),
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
    step=tr.state.global_step+1
    names=[]
    def block(s,t):
        with torch.no_grad():
            target=head(t).float()
        values,stats,keys=rows(head(s).float(),target,os.environ['OPSD_ARM'],check=step==1)
        if not names:names.extend(keys)
        return values.sum(),stats
    total=student.new_zeros((),dtype=torch.float32)
    counts=None
    for s,t in zip(student.split(32),teacher.split(32)):
        value,stats=checkpoint(block,s,t,use_reentrant=False)
        total=total+value
        counts=stats if counts is None else counts+stats
    sums=dict(zip(names,counts.tolist()))
    row=dict(step=step,positions=len(student),sums=sums,**tr.generation_summary)
    with (Path(tr.args.output_dir)/('stats-'+os.environ['RANK']+'.jsonl')).open('a') as fp:
        print(json.dumps(row,allow_nan=False),file=fp)
    value=total/max(sums['valid'],1)
    return (value,{'loss':value}) if return_outputs else value

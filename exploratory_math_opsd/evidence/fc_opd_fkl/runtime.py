import json
import os
import time
from pathlib import Path
import torch
import torch.distributed as dist
from transformers import TrainerCallback,AutoModelForCausalLM
from torch.utils.checkpoint import checkpoint
from objective import NAMES,loss_rows,metrics,regret,prefix_weights,weighted_rows

TEACHER='/mnt/data3/ForkAudit/models/Qwen3-8B'


def capture(tr,outputs):
    tr.sequences=[]
    for req in outputs:
        result,=req.outputs
        y=list(result.token_ids)
        assert result.finish_reason in ('stop','length') and 0<len(y)<=1024
        tr.sequences.append((list(req.prompt_token_ids),y))
        tr.counts[:3]+=torch.tensor([result.finish_reason=='stop',result.finish_reason=='length',len(y)],device=tr.counts.device)


def ordinary_loss(tr,model,inputs,return_outputs=False,num_items_in_batch=None):
    device=tr.accelerator.device
    arm=os.environ['OPSD_ARM']
    actor=tr.accelerator.unwrap_model(model)
    base=actor.get_base_model()
    head=base.get_output_embeddings()
    assert not head.weight.requires_grad
    if not hasattr(tr,'ordinary_teacher'):
        with torch.random.fork_rng(devices=[device]):
            tr.ordinary_teacher=AutoModelForCausalLM.from_pretrained(TEACHER,torch_dtype=torch.bfloat16,
                attn_implementation='flash_attention_2',device_map={'':device},local_files_only=True).eval().requires_grad_(False)
    teacher=tr.ordinary_teacher
    assert len(tr.sequences)==len(inputs['student_prompts'])
    seqs=[torch.tensor(p+y,device=device) for p,y in tr.sequences]
    ids=torch.nn.utils.rnn.pad_sequence(seqs,batch_first=True,padding_value=tr.processing_class.pad_token_id)
    positions=torch.arange(ids.size(1),device=device)
    lens=torch.tensor([len(v) for v in seqs],device=device)
    pr=torch.tensor([len(p) for p,_ in tr.sequences],device=device)
    attn=(positions<lens[:,None]).long()
    mask=(positions>=pr[:,None]-1)&(positions<lens[:,None]-1)
    kw=dict(input_ids=ids,attention_mask=attn,use_cache=False)
    with torch.no_grad(),actor.disable_adapter():
        bh=base.model(**kw).last_hidden_state[mask]
        th=teacher.model(**kw).last_hidden_state[mask]
    o=model(**kw,output_hidden_states=True,logits_to_keep=1)
    sh=o.hidden_states[-1][mask]
    del o
    lengths = [len(y) for _, y in tr.sequences]
    tokens = torch.cat([torch.tensor(y, device=device, dtype=torch.long) for _, y in tr.sequences])
    assert len(tokens) == len(sh) == len(th)
    with torch.no_grad():
        regrets = torch.cat([regret(teacher.lm_head(h), y)
                             for h, y in zip(th.split(32), tokens.split(32))])
        weights = prefix_weights(regrets, lengths)
        denominator = weights.sum()
        assert torch.isfinite(denominator) and denominator > 0
    def block(h,target_hidden,base_hidden,wi):
        student_logits=head(h)
        with torch.no_grad():
            target_logits=teacher.lm_head(target_hidden)
        loss_values=loss_rows(student_logits.float(),target_logits.float(),'OPD-FKL')
        loss=weighted_rows(loss_values,wi).sum()
        with torch.no_grad():
            counts=metrics(student_logits,target_logits,head(base_hidden),tr.eos)
            lp=(student_logits.float()/1.1).log_softmax(-1)
            entropy=-(lp.exp()*lp).sum(-1)
            counts=torch.cat((counts,torch.stack(((wi*entropy).sum(),(wi*loss_values.detach()).sum()))))
        return loss,counts

    total=sh.new_zeros((),dtype=torch.float32)
    for i in range(0,len(sh),32):
        a,z,b=[h[i:i+32] for h in (sh,th,bh)]
        value,counts=checkpoint(block,a,z,b,weights[i:i+32],use_reentrant=False)
        total=total+value
        tr.counts[4:-2]+=counts
    tr.counts[3]+=len(sh)
    tr.counts[-2]+=denominator
    tr.counts[-1]+=(regrets>4).sum()
    loss=total/denominator
    return (loss,{'loss':loss}) if return_outputs else loss


class Window(TrainerCallback):
    def __init__(self,tr):
        self.tr=tr
        tr.eos=json.loads((Path(os.environ['OPSD_MODEL'])/'generation_config.json').read_text())['eos_token_id']
        tr.counts=torch.zeros(8+len(NAMES),device=tr.accelerator.device,dtype=torch.float64)

    def on_train_begin(self,args,state,control,**kw):
        self.start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()

    def on_step_end(self,args,state,control,**kw):
        k=state.global_step
        if k!=1 and k%25: return
        v=self.tr.counts.clone()
        dist.all_reduce(v)
        n,cap,tokens,pos,*sums=v.tolist()
        assert n+cap==(32 if k==1 else 800) and tokens==pos
        gpu=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=v.device)
        dist.all_reduce(gpu,op=dist.ReduceOp.MAX)
        if state.is_world_process_zero:
            row=dict(step=k,responses=int(n+cap),natural=n/(n+cap),cap=cap/(n+cap),mean_length=tokens/(n+cap),
                     positions=int(pos),seconds=time.monotonic()-self.start,peak_allocated_bytes=int(gpu[0]),
                     peak_reserved_bytes=int(gpu[1]),**dict(zip(NAMES,[x/pos for x in sums])))
            weighted_h, weighted_kl, mass, hits = sums[-4:]
            row.update(mean_weight=mass/pos,regret_hit_rate=hits/pos,
                       weighted_entropy=weighted_h/mass,weighted_teacher_fkl=weighted_kl/mass)
            with (Path(args.output_dir)/'windows.jsonl').open('a') as f: print(json.dumps(row),file=f)
        if k%25==0:
            self.tr.counts.zero_()
            self.start=time.monotonic()
            torch.cuda.reset_peak_memory_stats()

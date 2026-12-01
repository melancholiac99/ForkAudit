import json
import os
import time
from pathlib import Path
import torch
import torch.distributed as dist
from transformers import TrainerCallback,AutoModelForCausalLM
from torch.utils.checkpoint import checkpoint
from objective import NAMES, T, union_rkl32_rows, first_fork, splice, metrics

TEACHER='/mnt/data3/ForkAudit/models/Qwen3-8B'


def capture(tr,outputs):
    tr.sequences=[]
    for req in outputs:
        result,=req.outputs
        y=list(result.token_ids)
        assert result.finish_reason in ('stop','length') and 0<len(y)<=1024
        tr.sequences.append((list(req.prompt_token_ids),y))
        tr.counts[:3]+=torch.tensor([result.finish_reason=='stop',result.finish_reason=='length',len(y)],device=tr.counts.device)


def batch_inputs(sequences, device, pad):
    seqs=[torch.tensor(p+y,device=device) for p,y in sequences]
    ids=torch.nn.utils.rnn.pad_sequence(seqs,batch_first=True,padding_value=pad)
    positions=torch.arange(ids.size(1),device=device)
    lens=torch.tensor([len(v) for v in seqs],device=device)
    pr=torch.tensor([len(p) for p,_ in sequences],device=device)
    attn=(positions<lens[:,None]).long()
    mask=(positions>=pr[:,None]-1)&(positions<lens[:,None]-1)
    kw=dict(input_ids=ids,attention_mask=attn,use_cache=False)
    return kw, mask

@torch.no_grad()
def recover(teacher, prefixes, budgets, eos, pad, device):
    from transformers import StoppingCriteria, StoppingCriteriaList
    width = max(map(len,prefixes))
    ids = torch.full((len(prefixes),width),pad,dtype=torch.long,device=device)
    attention = torch.zeros_like(ids)
    for i,prefix in enumerate(prefixes):
        ids[i,-len(prefix):] = torch.tensor(prefix,device=device)
        attention[i,-len(prefix):] = 1
    caps = torch.tensor(budgets,device=device)
    class PerRowBudget(StoppingCriteria):
        def __call__(self,input_ids,scores,**kwargs):
            return input_ids.shape[-1]-width >= caps
    output = teacher.generate(input_ids=ids,attention_mask=attention,do_sample=False,
        use_cache=True,max_new_tokens=max(budgets),eos_token_id=eos,pad_token_id=pad,
        stopping_criteria=StoppingCriteriaList([PerRowBudget()]))
    eos_ids = {eos} if isinstance(eos,int) else set(eos)
    tails = []
    for row,limit in zip(output[:,width:].tolist(),budgets):
        tail = row[:limit]
        end = next((j+1 for j,token in enumerate(tail) if token in eos_ids),len(tail))
        tails.append(tail[:end])
    return tails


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
    pad = tr.processing_class.pad_token_id
    original = tr.sequences
    kw, mask = batch_inputs(original, device, pad)
    with torch.no_grad():
        hidden = teacher.model(**kw).last_hidden_state[mask]
        sampled = torch.tensor([token for _, y in original for token in y],device=device)
        assert len(hidden) == len(sampled)
        costs = []
        for h, y in zip(hidden.split(32),sampled.split(32)):
            logits = teacher.lm_head(h).float()
            costs.append((logits.amax(-1) - logits.gather(1,y[:,None])[:,0])/T)
        regrets = torch.cat(costs)
        assert torch.isfinite(regrets).all() and (regrets >= 0).all()
        lengths = [len(y) for _, y in original]
        forks = [first_fork(r) for r in regrets.split(lengths)]
        hits = [i for i,j in enumerate(forks) if j is not None]
        paths = list(original)
        reps = list(hidden.split(lengths))
        generated = 0
        if hits and arm != 'OPD-UnionRKL':
            torch.cuda.synchronize(device)
            start = time.monotonic()
            prefixes = [original[i][0] + original[i][1][:forks[i]] for i in hits]
            budgets = [min(64 if arm=='FB-OPD-64' else 1024, 1024-forks[i]) for i in hits]
            tails = recover(teacher, prefixes, budgets, tr.eos, pad, device)
            torch.cuda.synchronize(device)
            tr.teacher_seconds += time.monotonic()-start
            for i, tail in zip(hits,tails):
                prompt, answer = original[i]
                paths[i] = (prompt,splice(answer,forks[i],tail))
                generated += len(tail)
            changed_kw, changed_mask = batch_inputs([paths[i] for i in hits],device,pad)
            changed = teacher.model(**changed_kw).last_hidden_state[changed_mask]
            for i, h in zip(hits, changed.split([len(paths[i][1]) for i in hits])):
                reps[i] = h
            kw, mask = batch_inputs(paths,device,pad)
        th = torch.cat(reps)
        tr.fork_counts += torch.tensor([len(hits),sum(forks[i] for i in hits),generated],device=device)
    with torch.no_grad(),actor.disable_adapter():
        bh=base.model(**kw).last_hidden_state[mask]

    o=model(**kw,output_hidden_states=True,logits_to_keep=1)
    sh=o.hidden_states[-1][mask]
    assert len(sh)==len(th)==sum(len(y) for _, y in paths)
    del o
    def block(h,target_hidden,base_hidden):
        student_logits=head(h)
        with torch.no_grad():
            target_logits=teacher.lm_head(target_hidden)
        loss=union_rkl32_rows(student_logits.float(),target_logits.float()).sum()
        with torch.no_grad():
            counts=metrics(student_logits,target_logits,head(base_hidden),tr.eos)
        return loss,counts

    total=sh.new_zeros((),dtype=torch.float32)
    for i in range(0,len(sh),32):
        a,z,b=[h[i:i+32] for h in (sh,th,bh)]
        value,counts=checkpoint(block,a,z,b,use_reentrant=False)
        total=total+value
        tr.counts[4:]+=counts
    tr.counts[3]+=len(sh)
    loss=total/len(sh)
    return (loss,{'loss':loss}) if return_outputs else loss


class Window(TrainerCallback):
    def __init__(self,tr):
        self.tr=tr
        tr.eos=json.loads((Path(os.environ['OPSD_MODEL'])/'generation_config.json').read_text())['eos_token_id']
        tr.fork_counts=torch.zeros(3,device=tr.accelerator.device,dtype=torch.float64)
        tr.teacher_seconds=0.0
        tr.counts=torch.zeros(4+len(NAMES),device=tr.accelerator.device,dtype=torch.float64)

    def on_train_begin(self,args,state,control,**kw):
        self.start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()

    def on_step_end(self,args,state,control,**kw):
        k=state.global_step
        if k!=1 and k%25: return
        v=self.tr.counts.clone()
        dist.all_reduce(v)
        n,cap,tokens,pos,*sums=v.tolist()
        assert n+cap==(32 if k==1 else 800)
        fork=self.tr.fork_counts.clone()
        dist.all_reduce(fork)
        hits,indices,generated=fork.tolist()
        elapsed=torch.tensor(self.tr.teacher_seconds,device=v.device,dtype=torch.float64)
        dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
        gpu=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=v.device)
        dist.all_reduce(gpu,op=dist.ReduceOp.MAX)
        if state.is_world_process_zero:
            row=dict(step=k,responses=int(n+cap),natural=n/(n+cap),cap=cap/(n+cap),mean_length=tokens/(n+cap),
                     fork_trigger_rate=hits/(n+cap),mean_fork_pos=indices/hits if hits else None,
                     teacher_gen_tokens_per_resp=generated/(n+cap),teacher_gen_seconds=elapsed.item(),
                     supervised_mean_length=pos/(n+cap),positions=int(pos),seconds=time.monotonic()-self.start,peak_allocated_bytes=int(gpu[0]),
                     peak_reserved_bytes=int(gpu[1]),**dict(zip(NAMES,[x/pos for x in sums])))
            with (Path(args.output_dir)/'windows.jsonl').open('a') as f: print(json.dumps(row),file=f)
        if k%25==0:
            self.tr.fork_counts.zero_()
            self.tr.teacher_seconds=0.0
            self.tr.counts.zero_()
            self.start=time.monotonic()
            torch.cuda.reset_peak_memory_stats()

    def on_save(self,args,state,control,**kwargs):
        import shutil
        # Pause only at a completed checkpoint, leaving room for the next full save.
        available = shutil.disk_usage(args.output_dir).free
        pause = torch.tensor(int(available < 2*1024**3), device=self.tr.counts.device)
        dist.all_reduce(pause,op=dist.ReduceOp.MAX)
        if pause.item() and state.global_step < 200:
            print(f'Paused after checkpoint {state.global_step}: {available} bytes free',flush=True)
            control.should_training_stop = True
        return control

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from peft import get_peft_model_state_dict
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint
from transformers import TrainerCallback

from objective import correction


def finite_loss(tr, model, inputs, return_outputs=False):
    actor = tr.accelerator.unwrap_model(model)
    base = actor.get_base_model()
    head = base.get_output_embeddings()
    assert tr.fixed_teacher and tr.temperature == 1.1 and tr.beta == 0 and tr.jsd_token_clip == .05
    assert not head.weight.requires_grad
    st = inputs['student_prompt_length']
    tt = inputs['teacher_prompt_length']
    valid = inputs['labels'][:, st:] != -100

    def kwargs(key):
        return dict(input_ids=inputs[key+'_input_ids'], attention_mask=inputs[key+'_attention_mask'], use_cache=False)

    # Preserve upstream prompt padding and the distinct teacher / student slices.
    out = model(**kwargs('student'), output_hidden_states=True, logits_to_keep=1)
    sh = out.hidden_states[-1][:, st-1:-1][valid]
    del out
    with torch.no_grad(), actor.disable_adapter():
        th = base.model(**kwargs('teacher')).last_hidden_state[:, tt-1:-1][valid]
        bh = base.model(**kwargs('student')).last_hidden_state[:, st-1:-1][valid]

    def block(s, t, b):
        student = head(s).float()
        with torch.no_grad():
            teacher = head(t).float()
            baseline = head(b).float()
        official = tr.generalized_jsd_loss(student, teacher, beta=0, temperature=1.1, token_clip=.05, reduction='sum')
        extra, stats, _ = correction(student, teacher, baseline)
        return official + extra.sum(), stats, official.detach()

    total = sh.new_zeros((), dtype=torch.float32)
    for s,t,b in zip(sh.split(32), th.split(32), bh.split(32)):
        value, stats, original = checkpoint(block,s,t,b,use_reentrant=False)
        total = total + value
        tr.finite_rows.append(stats)
        tr.original_sum += original
    loss = total / len(sh)
    return (loss, {'loss':loss}) if return_outputs else loss


class Monitor(TrainerCallback):
    def __init__(self, trainer):
        self.tr = trainer

    def on_train_begin(self,args,state,control,**kwargs):
        path = Path(args.resume_from_checkpoint)
        k = state.global_step
        rank = self.tr.accelerator.process_index
        assert int(path.name.split('-')[-1]) == k >= 100
        live = self.tr.model_wrapped.optimizer.optimizer.state_dict()['state']
        shard = path/f'global_step{k}'/f'bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt'
        stored = torch.load(shard, map_location='cpu', weights_only=False)['optimizer_state_dict']['base_optimizer_state']['state']
        assert live.keys() == stored.keys() and live
        for i in live:
            for key in ('exp_avg','exp_avg_sq','step'):
                assert torch.equal(torch.as_tensor(live[i][key]).cpu(), torch.as_tensor(stored[i][key]).cpu()), (i,key)
        scheduler = torch.load(path/'scheduler.pt',map_location='cpu',weights_only=False)
        current = self.tr.lr_scheduler.state_dict()
        for key in ('last_epoch','_step_count','_last_lr','base_lrs'):
            assert scheduler[key] == current[key], key
        actor = self.tr.accelerator.unwrap_model(self.tr.model_wrapped)
        loaded = get_peft_model_state_dict(actor,save_embedding_layers=False)
        saved = load_file(str(path/'adapter_model.safetensors'))
        assert loaded.keys() == saved.keys()
        for key in saved:
            assert torch.equal(loaded[key].cpu(), saved[key].to(loaded[key].dtype)), key
        receipt = dict(step=k, rank=rank, optimizer_groups=len(live), adapter_tensors=len(saved), scheduler=scheduler)
        (Path(args.output_dir)/f'resume-{k}-{rank}.json').write_text(json.dumps(receipt,default=str))
        self.rank=rank

    def on_step_begin(self,args,state,control,**kw):
        self.start=time.monotonic()
        self.tr.finite_rows=[]
        self.tr.original_sum=torch.zeros((),device=self.tr.accelerator.device)
        torch.cuda.reset_peak_memory_stats()

    def on_step_end(self,args,state,control,**kw):
        x=torch.cat(self.tr.finite_rows).cpu().numpy()
        has,b0,ratio,cf,original,recovery,binary,extra=x.T
        usable=(has>0)&(b0>=1e-8)
        k=state.global_step
        folder=Path(args.output_dir)
        np.save(folder/f'ratios-{k}-{self.rank}.npy',ratio[usable])
        row=dict(step=k,rank=self.rank,positions=len(x),nonempty=int(has.sum()),tiny=int(has.sum()-usable.sum()),
                 repulsion=int((cf>0).sum()),restore=int((cf<0).sum()),original_l1=float(original.sum(dtype='f8')),
                 recovery_l1=float(recovery.sum(dtype='f8')),binary_sum=float(binary.sum(dtype='f8')),
                 weighted_binary_sum=float(extra.sum(dtype='f8')),official_sum=self.tr.original_sum.item(),
                 seconds=time.monotonic()-self.start,peak_bytes=torch.cuda.max_memory_allocated())
        with (folder/f'steps-{self.rank}.jsonl').open('a') as f:
            print(json.dumps(row,allow_nan=False),file=f)

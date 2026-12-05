"""Produce disjoint CPU frozen-prefix fixtures with the native models and template."""
from pathlib import Path
import os
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path('/run/selfrl')
OUT = BASE.resolve().parent / 'conditional-feedback'
OUT.mkdir(exist_ok=True)

@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    rows = pq.read_table(BASE/'probe.parquet').to_pylist()[:64]
    assert len(set(r['extra_info']['index'] for r in rows)) == 64
    tok = AutoTokenizer.from_pretrained(BASE/'student',local_files_only=True)
    def load(name):
        return AutoModelForCausalLM.from_pretrained(BASE/name,dtype=torch.bfloat16,
            attn_implementation='sdpa',local_files_only=True).eval().requires_grad_(False)
    s,t = load('student'),load('teacher')
    for part, subset, seed in [('calibration',rows[:32],42001),('diagnostic',rows[32:],42002)]:
        torch.manual_seed(seed)
        states=[]
        for i in range(0,len(subset),8):
            batch=subset[i:i+8]
            prompts=[tok.apply_chat_template(r['prompt'],add_generation_prompt=True) for r in batch]
            length=max(map(len,prompts))
            x=torch.tensor([[tok.pad_token_id]*(length-len(p))+p for p in prompts])
            mask=torch.tensor([[0]*(length-len(p))+[1]*len(p) for p in prompts])
            ys=s.generate(x,attention_mask=mask,max_new_tokens=64,do_sample=True,temperature=1.,top_p=1.,top_k=0,
                          pad_token_id=tok.pad_token_id)[:,length:]
            for row,p,y in zip(batch,prompts,ys):
                end=(y==tok.eos_token_id).nonzero()
                if end.numel(): y=y[:int(end[0])+1]
                seq=torch.tensor([p+y.tolist()])
                def lp(m):
                    return m(seq,use_cache=False,logits_to_keep=len(y)+1).logits[0,:-1].float().log_softmax(-1)
                v,ids=lp(s).topk(16)
                states.append(dict(qid=row['extra_info']['index'],prompt=p,answer=y,ids=ids,s=v,t=lp(t).gather(-1,ids)))
        tmp=OUT/(part+'.tmp');torch.save(states,tmp);tmp.replace(OUT/(part+'.pt'))
        print(part,len(states),sum(len(r['answer']) for r in states),flush=True)

if __name__=='__main__':run()

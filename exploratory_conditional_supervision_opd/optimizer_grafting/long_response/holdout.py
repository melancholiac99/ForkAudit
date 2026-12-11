"""Generate common evaluation prefixes and score a frozen Base Top16 clipped objective."""
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from train import BASE, ROOT


def save(path, value):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, allow_nan=False)+'\n')
    tmp.replace(path)


def panel(cap, dest):
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(BASE/'student',local_files_only=True)
    rows = pq.read_table(BASE/'probe.parquet').to_pylist()[:32]
    train = pq.read_table(BASE/'train.parquet').to_pylist()
    def prompt(r):
        return r['prompt'][0]['content']
    ids = [str(r['extra_info']['index']) for r in rows]
    assert len(set(ids)) == len(set(map(prompt, rows))) == 32
    assert set(ids).isdisjoint(str(r['extra_info']['index']) for r in train)
    assert set(map(prompt, rows)).isdisjoint(map(prompt, train))
    prompts = [tok.apply_chat_template(r['prompt'], add_generation_prompt=True) for r in rows]
    model = LLM(model=str(BASE/'student'), dtype='bfloat16',max_model_len=cap+1024,
                seed=42,gpu_memory_utilization=.8,tensor_parallel_size=1)
    outputs = model.generate([{'prompt_token_ids':p} for p in prompts],
                             [SamplingParams(n=1,temperature=1.,top_p=1.,top_k=-1,seed=42000+i,max_tokens=cap)
                              for i in range(len(rows))])
    save(dest,[dict(qid=q,prompt=p,answer=list(o.outputs[0].token_ids)) for q,p,o in zip(ids,prompts,outputs,strict=True)])


@torch.inference_mode()
def score(folder):
    bank = json.loads((folder/'panel.json').read_text())
    def model(path):
        return AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.float32,attn_implementation='sdpa').to('cuda').eval()
    def batches(net, row):
        seq = torch.tensor([row['prompt']+row['answer']],device='cuda')
        hidden = net.model(seq,use_cache=False).last_hidden_state[0,len(row['prompt'])-1:-1]
        for chunk in hidden.split(64):
            yield net.lm_head(chunk).log_softmax(-1)
    student, teacher = model(BASE/'student'), model(BASE/'teacher')
    frozen = []
    for row in bank:
        chunks = []
        for lp,t in zip(batches(student,row), batches(teacher,row),strict=True):
            p,ix=lp.topk(16)
            adv=p.double().softmax(-1)*(t.gather(-1,ix)-p).double()
            chunks.append((p.cpu(),ix.cpu(),adv.cpu()))
        frozen.append(chunks)
    del student,teacher
    result={}
    for arm in ('adam','graft'):
        net=model(folder/arm/'export')
        results=[]
        for row, chunks in zip(bank,frozen,strict=True):
            gains=[]
            for lp,(p,ix,a) in zip(batches(net,row),chunks,strict=True):
                ratio=(lp.gather(-1,ix.cuda()).cpu()-p).double().clamp(-20,20).exp()
                obj=torch.minimum(a*ratio,a*ratio.clamp(.8,1.2))
                obj=torch.where(a<0, torch.maximum(3*a,obj),obj)
                gains.append((obj-a).sum(-1))
            g=torch.cat(gains)
            assert len(g)==len(row['answer']) and torch.isfinite(g).all()
            results.append(dict(qid=row['qid'],n=len(g),prefix_sum=g[:2048].sum().item(),tail_sum=g[2048:].sum().item()))
        result[arm]=results
        del net
    rng=np.random.default_rng(42)
    draws=rng.integers(32,size=(10000,32))
    summary={}
    for seg in ('prefix','tail','all'):
        lengths=np.array([r['n'] for r in result['adam']])
        weights={'prefix':np.minimum(2048,lengths),'tail':np.maximum(0,lengths-2048),'all':lengths}[seg]
        sums={arm:np.array([{'prefix':r['prefix_sum'],'tail':r['tail_sum'],'all':r['prefix_sum']+r['tail_sum']}[seg] for r in rows]) for arm,rows in result.items()}
        ok=weights[draws].sum(1)>0
        if weights.sum():
            diff=sums['graft']-sums['adam']
            sampled=diff[draws][ok].sum(1)/weights[draws][ok].sum(1)
            summary[seg]=dict(tokens=int(weights.sum()),questions=int((weights>0).sum()),
                              mean={k:v.sum()/weights.sum() for k,v in sums.items()},
                              paired=[diff.sum()/weights.sum(),*np.percentile(sampled,[2.5,97.5])])
        else:
            summary[seg]=dict(tokens=0,questions=0)
    save(folder/'holdout.json',dict(rows=result,summary=summary))


if __name__=='__main__':
    cap=int(sys.argv[2])
    folder=ROOT/str(cap)
    if sys.argv[1]=='panel':
        panel(cap,folder/'panel.json')
    else:
        score(folder)

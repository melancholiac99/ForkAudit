"""Register, select and score identical long assistant prefixes across three adapters."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import numpy as np
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data/ForkAudit/math-opsd')
BASE=ROOT/'models/Qwen3-1.7B'
SRC=('R@100','R-extension@200')
MODELS=(*SRC,'R-noclip@100')
CUT=16384
LIMIT=38912
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):
    tmp=p.with_suffix('.pending')
    tmp.write_text(json.dumps(v,ensure_ascii=False,separators=(',',':'))+'\n')
    tmp.replace(p)
def read(p):return json.loads(p.read_text())
def tokenhash(ids):return hashlib.sha256(np.asarray(ids,dtype='<i4').tobytes()).hexdigest()
def grader():
    sys.path.insert(0,'/mnt/data3/ForkAudit/ordinary-opd/cpu-libs')
    sys.path.insert(0,str(HERE.parent/'trajectory_audit/lambda_efficiency'))
    import measure
    return measure
def select():
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    pool={}; archives={}; receipts={}
    for name in SRC:
        path=ROOT/'run/evaluation'/name/'aime24/1001.json'
        receipt=read(path.with_name('1001.receipt.json'))
        assert sha(path)==receipt['sha256']
        a=read(path);archives[name]=a
        assert (a['seed'],a['enable_thinking'],a['max_new_tokens'])==(1001,True,LIMIT)
        metric=HERE.parent/('trajectory_audit/lambda_efficiency' if name==SRC[0] else 'ordinary_opd')/f'aime24_{name}.jsonl.gz'
        pool[name]={}
        with gzip.open(metric,'rt') as f:
            for line in f:
                row=json.loads(line);assert row['archive']==receipt['sha256']
                h=row['explicit']['first_right']
                if row['tokens']>CUT and (h is None or h>CUT):
                    pool[name].setdefault(row['hash'],[]).append((row['q'],row['j']))
        receipts[name]=dict(archive=receipt['sha256'],metrics=sha(metric))
    rng=random.Random(20261124)
    common=sorted(pool[SRC[0]].keys()&pool[SRC[1]].keys())
    assert len(common)>=12
    selected=rng.sample(common,12); records=[]
    measure=grader()
    for i,key in enumerate(selected):
        for name in SRC:
            q,j=rng.choice(sorted(pool[name][key]))
            example=archives[name]['results'][q]
            assert hashlib.sha256(example['problem'].encode()).hexdigest()==key
            text=example['generations'][j]['full_generation']
            enc=tok.backend_tokenizer.encode(text,add_special_tokens=False)
            ids=enc.ids[:CUT]; prefix=tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
            assert len(ids)==CUT and text.startswith(prefix) and tok.encode(prefix,add_special_tokens=False)==ids
            ev,_=measure.events(prefix,[b for _,b in enc.offsets[:CUT]],example['ground_truth'])
            assert not any(e[2] for e in ev)
            msg=example['problem']+'\n\nPlease reason step by step, and put your final answer within \\boxed{}.'
            prompt=tok.apply_chat_template([dict(role='user',content=msg)],tokenize=False,add_generation_prompt=True,enable_thinking=True)
            p=tok.encode(prompt,add_special_tokens=True)
            assert len(p)+LIMIT<=40960 and p==tok.apply_chat_template([dict(role='user',content=msg)],tokenize=True,add_generation_prompt=True,enable_thinking=True)
            records.append(dict(id=f'{i:02d}-'+name,question=key,problem=example['problem'],gold=example['ground_truth'],source=name,
                                sample=j,question_index=q,prompt=prompt,prompt_ids=p,prefix=prefix,prefix_ids=ids,input_hash=tokenhash(p+ids)))
    put(HERE/'prefixes.json',dict(archives=receipts,tokenizer_sha256=sha(BASE/'tokenizer.json'),seed=20261124,records=records))

def generate(name,lane):
    sys.path.insert(0,str(ROOT/'source/eval'))
    import evaluate_math as official
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest
    arm,k=name.split('@')
    ck=ROOT/f'run/{arm}/checkpoint-{k}'
    digest=sha(ck/'adapter_model.safetensors')
    receipt=read(ROOT/f'run/evaluation/{name}/aime24/1001.receipt.json')
    assert digest==receipt['adapter_sha256']
    pfx=read(HERE/'prefixes.json')
    records=[r for i,r in enumerate(pfx['records']) if (i//2)%2==lane]
    dst=HERE/f'continuations-{name}-{lane}.jsonl.gz'
    if dst.exists():
        with gzip.open(dst,'rt') as f:rows=[json.loads(s) for s in f]
        assert [r['input_hash'] for r in rows]==[r['input_hash'] for r in records] and all(r['adapter_sha256']==digest for r in rows)
        return
    llm,tok=official.load_vllm_model(str(BASE),str(ck),gpu_memory_utilization=.90,tensor_parallel_size=1,max_model_len=40960,enable_thinking=True)
    req=LoRARequest('checkpoint_lora',1,str(ck))
    llm.llm_engine.add_lora(req)
    assert 1 in llm.llm_engine.list_loras()
    inputs=[{'prompt_token_ids':r['prompt_ids']+r['prefix_ids']} for r in records]
    cfg=SamplingParams(n=1,seed=1001,temperature=1.,top_p=.95,top_k=-1,min_p=0.,presence_penalty=0.,max_tokens=LIMIT-CUT)
    out=llm.generate(inputs,cfg,lora_request=req,use_tqdm=True)
    pending=dst.with_suffix('.pending')
    with gzip.open(pending,'wt') as f:
        for r,o in zip(records,out,strict=True):
            assert tokenhash(o.prompt_token_ids)==r['input_hash']
            sample,=o.outputs
            assert sample.finish_reason in ('stop','length') and 0<len(sample.token_ids)<=LIMIT-CUT
            print(json.dumps(dict(id=r['id'],model=name,input_hash=r['input_hash'],adapter_sha256=digest,
                  suffix=sample.text,ids=list(sample.token_ids),finish=sample.finish_reason)),file=f)
    pending.replace(dst)
if __name__=='__main__':
    if sys.argv[1]=='select':select()
    else:generate(sys.argv[1],int(sys.argv[2]))

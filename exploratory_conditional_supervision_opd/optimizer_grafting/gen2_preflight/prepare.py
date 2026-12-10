"""On-policy short forks with genuine incoming optimizer history."""
import hashlib
import json
import sys
from pathlib import Path
import torch
import pyarrow.parquet as pq
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'delayed_feedback'))
sys.path.insert(0,str(HERE.parent/'block_transfer'))
from measure import inputs
from frozen_step import BASE, CACHE, hidden, load_net, rows, reset, snapshots, dump
from snapshot import WORK

STORE=WORK.parent/'gen2-preflight'
def prepare(step):
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    folder=STORE/str(step)
    folder.mkdir(parents=True,exist_ok=True)
    model=load_net(BASE,'cuda')
    reset(model,snapshots(step,'cuda')[0])
    teacher=load_net(BASE.parent/'teacher','cuda')
    tok=AutoTokenizer.from_pretrained(BASE)
    evals=inputs()+torch.load(BASE.parents[1]/'conditional-feedback/diagnostic.pt')
    excluded=evals+rows('B')
    excluded_ids={str(r['qid']) for r in excluded}
    excluded_prompts={tuple(r['prompt']) for r in excluded}
    if step==5:
        past=[r for k in (10,25) for r in json.loads((HERE/f'donors{k}.json').read_text())]
        excluded_ids.update(str(r['qid']) for r in past)
        excluded_prompts.update(tuple(r['prompt']) for r in past)
    bank=pq.read_table(BASE.parent/'train.parquet').to_pylist()
    seed=20261214 if step==5 else 20261213
    if step==5:
        excluded_ids.update(str(r['extra_info']['index']) for r in bank[:6400])
        former={json.dumps(r['prompt'],sort_keys=True) for r in bank[:6400]}
        bank=[r for r in bank[6400:] if json.dumps(r['prompt'],sort_keys=True) not in former]
    key=lambda r:hashlib.sha256((f'gen2-{seed}:'+str(r['extra_info']['index'])).encode()).digest()
    records=[]
    for r in sorted(bank,key=key):
        q=str(r['extra_info']['index'])
        ids=tok.apply_chat_template(r['prompt'],tokenize=True,add_generation_prompt=True)
        if hasattr(ids,'keys'): ids=ids['input_ids']
        if q in excluded_ids or tuple(ids) in excluded_prompts or len(ids)>1024:continue
        records.append(dict(qid=q,prompt=ids))
        excluded_ids.add(q)
        excluded_prompts.add(tuple(ids))
        if len(records)==(96 if step==5 else 64):break
    assert len(records)==(96 if step==5 else 64)
    features=[]
    with torch.no_grad():
        for start in range(0,len(records),8):
            batch=records[start:start+8]
            width=max(len(r['prompt']) for r in batch)
            ids=torch.tensor([[tok.pad_token_id]*(width-len(r['prompt']))+r['prompt'] for r in batch],device='cuda')
            mask=torch.tensor([[0]*(width-len(r['prompt']))+[1]*len(r['prompt']) for r in batch],device='cuda')
            torch.manual_seed(seed+start)
            out=model.generate(ids,attention_mask=mask,max_new_tokens=256 if start<64 else 64,do_sample=True,top_k=0,top_p=1.,temperature=1.,repetition_penalty=1.,pad_token_id=tok.pad_token_id,eos_token_id=model.config.eos_token_id,use_cache=True)[:,width:].tolist()
            for r,ans in zip(batch,out):
                if model.config.eos_token_id in ans:ans=ans[:ans.index(model.config.eos_token_id)+1]
                r['answer']=ans
                h,t=hidden(model,r),hidden(teacher,r)
                parts=[]
                for x,y in zip(h.split(64),t.split(64)):
                    p,ix=model.lm_head(x).log_softmax(-1).topk(16)
                    q=teacher.lm_head(y).log_softmax(-1).gather(1,ix)
                    parts.append((ix.cpu(),(p.double().softmax(1)*(q-p).double()).cpu()))
                features.append(tuple(torch.cat(v) for v in zip(*parts)))
            print('sampled',step,start+len(batch),flush=True)
    del teacher
    dump(HERE/f'donors{step}.json',records)
    if step==5:
        dump(HERE/'fresh-panel.json',records[64:])
        records=records[:64]
        features=features[:64]
        dump(HERE/'donors5.json',records)
    npos=sum(len(r['answer']) for r in records)
    for r,(ids,adv) in zip(records,features):
        h=hidden(model,r)
        leaf=h.detach().requires_grad_()
        for x,ix,a in zip(leaf.split(64),ids.split(64),adv.split(64)):
            lp=model.lm_head(x).log_softmax(-1).gather(1,ix.cuda())
            (lp.double()*a.cuda()).sum().div(npos).backward()
        h.backward(leaf.grad)
    energy=0.
    for n,p in model.named_parameters():
        energy+=p.grad.norm(dtype=torch.float64).item()**2
        torch.save(p.grad.cpu(),folder/f'{n}.pt')
        p.grad=None
    dump(folder/'receipt.json',dict(positions=npos,norm=energy**.5))
if __name__=='__main__':prepare(int(sys.argv[1]))

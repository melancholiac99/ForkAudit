"""Measure vocabulary-level transfer without updating either model."""
import json,time
from functools import partial
from itertools import islice
import torch
from transformers import AutoModelForCausalLM
from prep import BASE,D,read,save,sha

def batches(items,k=8):
    for i in range(0,len(items),k):yield items[i:i+k]

def kl(a,b):
    x=a.double().log_softmax(-1)
    return (x.exp()*(x-b.double().log_softmax(-1))).sum(-1)

@torch.inference_mode()
def run():
    start=time.monotonic(); x=read('inputs.json'); real=read('real_prefixes.json')
    prompts=x['prompts']; hs=x['prefixes']; groups=x['groups']
    models=[AutoModelForCausalLM.from_pretrained(BASE/m,dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda() for m in ('student','teacher')]
    pad=models[0].config.pad_token_id or 0
    def forward(seqs,positions):
        length=max(map(len,seqs))
        ids=torch.tensor([s+[pad]*(length-len(s)) for s in seqs],device='cuda')
        lengths=torch.tensor(list(map(len,seqs)),device='cuda')
        mask=torch.arange(length,device='cuda')[None,:]<lengths[:,None]
        rows=[i for i,ix in enumerate(positions) for _ in ix]; cols=[j for ix in positions for j in ix]
        assert all(0<=j<len(seqs[i]) for i,j in zip(rows,cols))
        values=[]
        for m in models:
            last=m.model(input_ids=ids,attention_mask=None,use_cache=False).last_hidden_state
            # Same BF16 lm_head as native Transformers; KL and transplant in FP64.
            values.append(m.lm_head(last[rows,cols]).float())
        return values[0],values[1]
    def unpack(a,b):
        return a,b-a
    q=groups['Self'][0]; p=prompts[q]['ids']; suffix=hs['P1_0']['ids']
    s,t=forward([p+suffix],[ [len(p+suffix)-1] ])
    a,b=forward([p+suffix,p+suffix],[ [len(p+suffix)-1],[len(p+suffix)-1] ])
    direct=models[1](torch.tensor([p+suffix],device='cuda'),use_cache=False,logits_to_keep=1).logits[0,-1].float()
    raw=kl(t,s).item(); err=kl(t,s+(t-s)).abs().item()
    native_delta=float((direct-t[0]).abs().max())
    print('native/reference check',raw,err,native_delta,flush=True)
    assert raw>0 and err<1e-10 and native_delta<1e-6
    # Compare log-ratio and raw-logit transfer for an actual cross-input source.
    src=prompts['paper']['ids']+suffix
    u,v=forward([src],[[len(src)-1]])
    transplant=s.double()+v.double()-u.double()
    lp=s.double().log_softmax(-1)+v.double().log_softmax(-1)-u.double().log_softmax(-1)
    equivalence=(lp.log_softmax(-1)-transplant.log_softmax(-1)).abs().max().item()
    assert equivalence<1e-10
    save('smoke.json',dict(base_kl=raw,self_kl=err,zero_recovery=1-kl(t,s).item()/raw,
        duplicate_batch_max_logit_difference=(b[0]-b[1]).abs().max().item(),native_tail_max_error=native_delta,
        logprob_vs_logits_max_error=equivalence,input_sha=sha(D/'inputs.json'),real_sha=sha(D/'real_prefixes.json')))
    cache={}
    pairs=[(name,h) for name in prompts for h in hs]
    pairs.sort(key=lambda k:len(prompts[k[0]]['ids'])+len(hs[k[1]]['ids']))
    for batch in batches(pairs):
        seqs=[prompts[n]['ids']+hs[h]['ids'] for n,h in batch]
        z0,z1=forward(seqs,[[len(s)-1] for s in seqs])
        for i,key in enumerate(batch):cache[key]=unpack(z0[i],z1[i])
    independent=sum((groups[g] for g in ('Math','Simple','Code','WildChat')),[])
    means={}
    for h in hs:
        m=torch.stack([cache[n,h][1] for n in independent]).double().mean(0)
        means[h]=m-m.mean()
    glob={h:torch.stack([v for k,v in means.items() if k!=h]).mean(0) for h in hs}
    glob['P3']=torch.stack(list(means.values())).mean(0)
    records=[]
    def measure(q,h,kind,depth,base,delta,sources):
        t1=base.double()+delta.double(); base=base.double()
        d0=kl(t1,base).item()
        tags=list(sources)
        shifts=torch.stack([sources[tag].double() for tag in tags])
        ds=kl(t1,base+shifts).tolist()
        for (group,anchor),v in zip(tags,ds):
            records.append(dict(question=q,prefix=h,kind=kind,depth=depth,group=group,anchor=anchor,base=d0,transfer=v))
    for q in groups['Self']:
        donors=x['donors'][q]
        for h,items in hs.items():
            src={(g,n):cache[n,h][1] for g,ns in donors.items() for n in ns}
            base,shift=cache[q,h]
            src.update({('Self',q):shift,('Zero','zero'):torch.zeros_like(base),('Global','global'):glob[h]})
            if h in x['paired_prefix']:src['Changed-prefix',x['paired_prefix'][h]]=cache[q,x['paired_prefix'][h]][1]
            measure(q,h,items['kind'],len(items['ids']),base,shift,src)
        deps=real[q]['depths']
        if not deps:continue
        names=[q]+[n for ns in donors.values() for n in ns]
        local={}
        for batch in batches(names):
            seqs=[prompts[n]['ids']+real[q]['ids'][:deps[-1]] for n in batch]
            pos=[[len(prompts[n]['ids'])+d-1 for d in deps] for n in batch]
            a,b=forward(seqs,pos)
            for idx,n in enumerate(batch):
                for j,d in enumerate(deps):
                    k=idx*len(deps)+j
                    local[n,d]=unpack(a[k],b[k])
        for d in deps:
            base,shift=local[q,d]
            src={(g,n):local[n,d][1] for g,ns in donors.items() for n in ns}
            src.update({('Self',q):shift,('Zero','zero'):torch.zeros_like(base),('Global','global'):glob['P3']})
            measure(q,f'P3_{d}','P3',d,base,shift,src)
    import gzip
    with gzip.open(D/'states.jsonl.gz','wt') as f:
        for r in records:f.write(json.dumps(r)+'\n')
    assert max(abs(r['transfer']) for r in records if r['group']=='Self')<1e-10
    assert max(abs(r['transfer']-r['base']) for r in records if r['group']=='Zero')<1e-10
    save('runtime.json',dict(seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),
        torch=torch.__version__,records=len(records),cached_manual_input_prefix_pairs=len(cache),model_dtype='BF16',statistic_dtype='FP64',temperature=1))
if __name__=='__main__':run()

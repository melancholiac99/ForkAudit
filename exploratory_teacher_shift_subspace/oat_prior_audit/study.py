import gzip
import json
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'mechanism_audit'))
from audit import cache,fetch_states,solver
from run import ROOT,X
SRC=D.parent.parent/'exploratory_teacher_shift_recovery'/'independent_rollouts'
OAT=Path('/mnt/data3/ForkAudit/models/Oat-Zero-1.5B')
K=(4,8,16,64)
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False)+'\n')
def template(q):
    return '<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n<|im_start|>user\n'+q+'<|im_end|>\n<|im_start|>assistant\n'
def prepare():
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    inv={c:k for k,c in bytes_to_unicode().items()}
    a,b=[read(p/'tokenizer.json') for p in (ROOT/'student',OAT)]
    assert a['decoder']==b['decoder'] and a['decoder']['type']=='ByteLevel'
    v,w=[x['model']['vocab'] for x in (a,b)]
    assert v==w and set(v.values())==set(range(151643))
    toks=[AutoTokenizer.from_pretrained(p) for p in (ROOT/'student',OAT)]
    added={r['id']:r['content'] for r in a['added_tokens']}
    syms={i:bytes(inv[c] for c in s) for s,i in v.items()}
    manifest={}
    for g,file in [('Math','Self.json'),('WildChat','WildChat.json')]:
        data=read(SRC/file); rows=read(D.parent/'states.json')[g]
        items=[]
        for r,meta in zip(data,rows):
            raw=X['prompts'][r['name']]['raw']
            assert X['prompts'][r['name']]['ids']==r['prompt_ids']
            assert toks[0].decode(r['prompt_ids'],clean_up_tokenization_spaces=False)==X['prompts'][r['name']]['text']
            pr=template(raw)
            p=toks[1].encode(pr,add_special_tokens=False)
            ps=[]
            for j in (0,8,16,24,31):
                depth=meta['pos'][j]
                ys=r['ids'][:depth]
                if any(y not in syms and y not in added for y in ys):
                    ps.append(dict(j=j,depth=depth,reason="prefix contains unassigned R1 output ID"));continue
                buf=b''.join(syms[y] if y in syms else added[y].encode() for y in ys)
                try: text=buf.decode('utf-8')
                except UnicodeDecodeError:
                    ps.append(dict(j=j,depth=depth,reason='incomplete or invalid UTF-8'));continue
                assert toks[0].decode(ys,clean_up_tokenization_spaces=False)==text
                ids=toks[1].encode(text,add_special_tokens=False)
                decoded=toks[1].decode(p+ids,clean_up_tokenization_spaces=False)
                if decoded!=pr+text:
                    off=next((i for i,(a,b) in enumerate(zip(decoded,pr+text)) if a!=b),min(len(decoded),len(pr+text)))
                    ps.append(dict(j=j,depth=depth,reason='native tokenizer round-trip changed text',expected=(pr+text)[max(0,off-10):off+20],observed=decoded[max(0,off-10):off+20]));continue
                ps.append(dict(j=j,depth=depth,ids=ids))
            items.append(dict(i=r['i'],name=r['name'],fold=meta['fold'],p=p,positions=ps))
        manifest[g]=items
    write(D/'alignment.json',manifest)
    write(D/'vocab.json',dict(common=len(v),oat_special=b['added_tokens'],r1_special=a['added_tokens'],
          output_sizes=[read(p/'config.json')['vocab_size'] for p in (ROOT/'student',OAT)],revision=read(OAT/'metadata.json')['sha']))
@torch.inference_mode()
def run(g,f):
    m=AutoModelForCausalLM.from_pretrained(OAT,dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda()
    s,t,meta=fetch_states(g,f)
    lut={(r['i'],r['index']):i for i,r in enumerate(meta)}
    selection=[];out=[]
    for row in read(D/'alignment.json')[g]:
        if row['fold']!=f:continue
        ps=[v for v in row['positions'] if 'ids' in v]
        seqs=[row['p']+v['ids'] for v in ps]
        size=max(map(len,seqs))
        assert size<=m.config.max_position_embeddings
        ids=torch.tensor([y+[0]*(size-len(y)) for y in seqs],device='cuda')
        h=m.model(ids,use_cache=False).last_hidden_state
        out.append(m.lm_head(h[range(len(ps)),[len(y)-1 for y in seqs]]).float())
        selection.extend(lut[row['i'],v['j']] for v in ps)
    del m
    oat=torch.cat(out).double();s,t=s[selection].double(),t[selection].double();meta=[meta[i] for i in selection]
    N=read(D/'vocab.json')['common']
    def other(z):return z[:,N:].logsumexp(1,keepdim=True)
    masses=[(other(z)-z.logsumexp(1,keepdim=True)).exp().flatten().tolist() for z in (s,oat,t)]
    write(D/f'mass_{g}_{f}.json',[dict(**r,r1=a,oat=b,teacher=c) for r,a,b,c in zip(meta,*masses)])
    rows=[]
    for mode in ('aggregate','ordinary'):
        def translate(z):return torch.cat([z[:,:N],other(z)],1) if mode=='aggregate' else z[:,:N]
        target=translate(t)
        q=target.log_softmax(1)
        for tag,input_z in [('R1',s),('Oat',oat)]:
            st=translate(input_z)
            init=(q.exp()*(q-st.log_softmax(1))).sum(1)
            for seed in (11,22,33):
                b=torch.load(cache/f'audit_Gaussian_{seed}.pt',map_location='cuda')[:,:N].double()
                if mode=='aggregate':b=torch.nn.functional.pad(b,(0,1))
                for k in K:
                    for off in range(0,len(st),8):
                        sl=slice(off,off+8)
                        c,it,ok,grad,dec=solver(st[sl],target[sl],b[:k])
                        end=(q[sl].exp()*(q[sl]-(st[sl]+c@b[:k]).log_softmax(1))).sum(1)
                        assert end.isfinite().all() and (end<=init[sl]+1e-9).all()
                        for j,r in enumerate(meta[sl]):
                            rows.append(dict(**r,mode=mode,model=tag,seed=seed,k=k,init=init[off+j].item(),end=end[j].item(),ok=ok[j].item(),iterations=it[j].item(),gradient=grad[j].item(),decrement=dec[j].item()))
    with gzip.open(D/f'fits_{g}_{f}.jsonl.gz','wt') as fp:
        for row in rows:fp.write(json.dumps(row)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:run(sys.argv[1],int(sys.argv[2]))

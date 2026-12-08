"""Frozen cross-student source intervention; each heavyweight stage is resumable."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parents[2])]
import data
import engine
from objective import events,basis_rows,uniform_head,moments,reconstruct,advantage

dest=Path('/mnt/data4/ForkAudit/oat-branch')
oat=Path('/mnt/data3/ForkAudit/models/Oat-Zero-1.5B')
T=data.MODEL.parent/'teacher'
models={'R1':data.MODEL,'Oat':oat}
table_path=Path('/mnt/data3/ForkAudit/teacher-shift-subspace/audit_Gaussian_11.pt')
alltargets=np.load(here.parent/'targets.npz')['targets']
targets=alltargets[alltargets[:,4]>0]
def save(obj,path):
    tmp=path.with_suffix('.partial')
    torch.save(obj,tmp);tmp.replace(path)
def save_json(obj,path):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def inputs():
    cap=data.load()
    r,o=[AutoTokenizer.from_pretrained(p,local_files_only=True) for p in (data.MODEL,oat)]
    vocab=json.loads((data.MODEL/'tokenizer.json').read_text())
    assert vocab['model']['vocab']==json.loads((oat/'tokenizer.json').read_text())['model']['vocab']
    inv={v:k for k,v in bytes_to_unicode().items()}
    bt={i:bytes(inv[c] for c in s) for s,i in vocab['model']['vocab'].items()}
    special={z['id']:z['content'] for z in vocab['added_tokens']}
    for x in cap:
        n=int(x['pred'][0])+1
        pr=r.decode(x['tok'][:n],clean_up_tokenization_spaces=False)
        raw=pr.split('<｜User｜>',1)[1].rsplit('<｜Assistant｜>',1)[0]
        pref='<|im_start|>system\nPlease reason step by step, and put your final answer within \\boxed{}.<|im_end|>\n<|im_start|>user\n'+raw+'<|im_end|>\n<|im_start|>assistant\n'
        tok=o.encode(pref,add_special_tokens=False)
        assert o.decode(tok,clean_up_tokenization_spaces=False)==pref
        pred=[];valid=[];text=bytearray()
        for y in x['tok'][n:].tolist():
            pred.append(len(tok)-1)
            try:text.decode(); valid.append(True)
            except UnicodeDecodeError:valid.append(False)
            if y in bt: tok.append(y);text.extend(bt[y])
            else:
                piece=special[y];tok.extend(o.encode(piece,add_special_tokens=False));text.extend(piece.encode())
        assert len(pred)==len(x['pred']) and max(pred)<4096
        for p in np.unique(targets[targets[:,0]==x['q'],1].astype(int)):
            rawtext=r.decode(x['tok'][n:n+p],clean_up_tokenization_spaces=False)
            assert valid[p] and o.decode(tok[:pred[p]+1],clean_up_tokenization_spaces=False)==pref+rawtext
        x.update(oat_tok=torch.tensor(tok),oat_pred=torch.tensor(pred),valid=torch.tensor(valid))
    return cap

def load_model(path):
    return AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32,attn_implementation='eager',local_files_only=True).eval().cuda()

def packet(x,arm):
    p=dest/f"score-{arm}-{x['q']}.pt"
    return dict(tok=x['oat_tok'] if arm=='Oat' else x['tok'],
                pred=x['oat_pred'] if arm=='Oat' else x['pred'],
                coeff=x['coeff'],**torch.load(p,map_location='cpu',weights_only=True))

@torch.no_grad()
def score(cap,arm):
    if all((dest/f"score-{arm}-{x['q']}.pt").exists() for x in cap):return
    stu=load_model(models[arm]); teacher=load_model(T);table=torch.load(table_path,map_location='cuda')
    for x in cap:
        q=x['q'];path=dest/f'score-{arm}-{q}.pt'
        if path.exists():continue
        st={'tok':x['oat_tok'],'pred':x['oat_pred']} if arm=='Oat' else x
        def hidden(model,item):
            return model.model(**engine.kw(item,int(item['pred'][-1])+1))[0][0,item['pred'].cuda()]
        sh=hidden(stu,st);th=hidden(teacher,x)
        parts=[]
        for j in range(0,len(sh),32):
            z=stu.lm_head(sh[j:j+32]);v=teacher.lm_head(th[j:j+32])
            ids=z[:,:151643].topk(16).indices
            lp=events(z,ids);lq=events(v,ids)
            b=basis_rows(table,ids,8)
            fit,err,_=reconstruct(uniform_head(lp),b,moments(b,lq))
            assert err.max()<1e-9
            c=advantage(lp,fit).float()*x['valid'][j:j+32,None].cuda()
            parts.append([s.cpu() for s in (ids,lp[:,:16].float(),c,lq[:,:16].float())])
        save(dict(zip(('ids','lp','c','lq'),map(torch.cat,zip(*parts)))),path)
        print('scores',arm,q,flush=True)
    del stu,teacher
    torch.cuda.empty_cache()

@torch.no_grad()
def margin(model,params,x,t):
    rows=x['pred'][t[:,1].astype(int)].cuda()
    ids=torch.tensor(t[:,2:4],dtype=torch.long,device='cuda')
    body={k[6:]:v for k,v in params.items() if k.startswith('model.')}
    h=torch.func.functional_call(model.model,body,(),engine.kw(x,int(rows.max())+1))[0][0,rows]
    w=params['model.embed_tokens.weight'] if model.config.tie_word_embeddings else params['lm_head.weight']
    return ((w[ids[:,0]]-w[ids[:,1]])*h).sum(-1).cpu().numpy()
def effects(model,params,x,t,g):
    p=engine.first_step(params,g)
    return margin(model,p,x,t)-margin(model,params,x,t)
def replay(cap,arm):
    model=load_model(models[arm])
    params=dict(model.named_parameters());fp=dest/f'full-{arm}.pt'
    if not fp.exists():
        model.zero_grad(set_to_none=True)
        for item in cap:engine.accumulate(model,packet(item,arm))
        g=engine.collect(model)
        save({k:v.cpu() for k,v in g.items()},fp)
        del g
    for item in cap:
        q=item['q'];t=targets[targets[:,0]==q]
        path=dest/f'effects-{arm}-{q}.pt'
        if not len(t) or path.exists():continue
        x=packet(item,arm)
        g={k:v.cuda() for k,v in torch.load(fp,mmap=True,weights_only=True).items()}
        full=effects(model,params,x,t,g);del g
        g=engine.getgrad(model,x);traj=effects(model,params,x,t,g);del g
        own=np.zeros(len(t)); reverse=np.zeros(len(t),bool);in_top=np.zeros(len(t),bool)
        # Also retain support-independent initial pair margins and native C strength.
        base=margin(model,params,x,t);force=np.full(len(t),np.nan)
        for pos in np.unique(t[:,1].astype(int)):
            use=t[:,1]==pos;g=engine.getgrad(model,x,pos)
            own[use]=effects(model,params,x,t[use],g);del g
            lp=x['lp'][pos]; pc=lp.exp();c=x['c'][pos]
            ga=lp.softmax(0)*(x['lq'][pos]-lp);ga=ga-pc*ga.sum()
            gc=c-pc*c.sum()
            for k in np.where(use)[0]:
                ii=[(x['ids'][pos]==int(i)).nonzero().flatten() for i in t[k,2:4]]
                if all(len(i)==1 for i in ii):
                    u,v=[i.item() for i in ii];in_top[k]=True
                    force[k]=float(gc[u]-gc[v])
                    reverse[k]=min(pc[u],pc[v])>=.05 and ga[u]>ga[v] and force[k]<0
        save({k:torch.as_tensor(v) for k,v in dict(full=full,traj=traj,own=own,base=base,
                                                   reverse=reverse,in_top=in_top,force=force).items()},path)
        print('replayed',arm,q,flush=True)
    del model
    torch.cuda.empty_cache()

def summary():
    records={}
    for arm in models:
        packets=[torch.load(dest/f'effects-{arm}-{q}.pt',weights_only=True) for q in np.unique(targets[:,0].astype(int))]
        records[arm]={k:torch.cat([p[k] for p in packets]).numpy() for k in packets[0]}
    q=targets[:,0].astype(int);qs,inv=np.unique(q,return_inverse=True)
    W=np.random.default_rng(42).multinomial(len(qs),np.full(len(qs),1/len(qs)),size=10000)
    def paired(val,mask):
        den=W@np.bincount(inv[mask],minlength=len(qs));num=W@np.bincount(inv[mask],val[mask],minlength=len(qs))
        return [float(val[mask].mean()),*np.quantile(num[den>0]/den[den>0],[.025,.975]).tolist()] if mask.any() else None
    r,o=records.values()
    out={}
    for name,m in [('all',np.ones(len(q),bool)),('both_local_reverse',r['reverse']&o['reverse']),
                   ('both_self_negative',(r['own']<0)&(o['own']<0)),
                   ('both_local_reverse_and_self_negative',r['reverse']&o['reverse']&(r['own']<0)&(o['own']<0))]:
        out[name]={'pairs':int(m.sum()),'prompts':len(np.unique(q[m]))}
        if m.any():
            for arm,z in records.items():
                out[name][arm]={k:float((z[k][m]>0).mean()) for k in ('own','traj','full')}
            out[name]['increment_R1_minus_Oat']=paired((r['traj']-r['own'])-(o['traj']-o['own']),m)
            out[name]['trajectory_positive_rate_difference']=paired((r['traj']>0).astype(float)-(o['traj']>0),m)
    out['counts']={arm:{k:int(z[k].sum()) for k in ('reverse','in_top')} for arm,z in records.items()}
    out['native_R1_reproduction']=dict(self_positive=int((r['own']>0).sum()),trajectory_positive=int((r['traj']>0).sum()))
    np.savez_compressed(here/'responses.npz',targets=targets,**{arm+'_'+k:v for arm,z in records.items() for k,v in z.items()})
    save_json(out,here/'results.json')
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    cap=inputs()
    save_json({'valid':sum(int(x['valid'].sum()) for x in cap),'all':sum(len(x['valid']) for x in cap)},dest/'alignment.json')
    for arm in ('Oat','R1'):
        score(cap,arm);replay(cap,arm)
    summary()

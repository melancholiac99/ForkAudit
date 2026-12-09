"""Forward-only function and short greedy task probes of reconstructed FP32 weights."""
import json
import math
import sys
import numpy as np
import torch
from transformers import AutoTokenizer
from weights import BASE,CACHE,HERE,Weights

sys.path.insert(0,str(HERE.parent/'full_model_pc'))
from objectives import clipped,components,gap,load_model,point,project
sys.path.insert(0,str(HERE.parents[1]/'exploratory_selfrl_opd'))
from benchmark import questions,graders,INSTRUCTION

ARMS=('base','matrixA','nativeA','oracle','common','F','matched','stable','unstable','plain','high','low')


@torch.no_grad()
def assign(model,w,arm):
    total=0.
    for name,p in model.named_parameters():
        b=w.get('B',name).to(device=p.device,dtype=p.dtype)
        if arm=='nativeA' or (arm=='matrixA' and p.ndim==2):
            p.copy_(w.get('A',name))
        elif arm=='base' or p.ndim!=2:
            p.copy_(b)
        else:
            f=torch.load(CACHE/'rows'/(name+'.pt'),mmap=True)
            if arm in ('plain','high','low'):
                u,v=f['axes64']
                core=f[arm].diag()
            else:
                u,core,v=f['common' if arm=='matched' else arm]
                if arm=='matched':
                    core=core*(f['oracle'][1].norm()/core.norm())
            d=(u.to(p.device)@core.to(p.device))@v.to(p.device).T
            p.copy_(b+d)
            del d
        total+=sum(float(x.double().square().sum()) for x in (p-b).flatten().split(1<<20))
    return math.sqrt(total)


def prepare_panel():
    rows=torch.load('/mnt/data5/ForkAudit/pc-fusion/Base.pt')[16:]
    assert len(rows)==48
    for r in rows:
        for k in ('ids','old','lp','t','lq'):
            r[k]=r[k].cuda()
        old=r['old']
        r['pairs']=torch.triu((old[:,:,None]-old[:,None,:]).abs()<=math.log(1.10),diagonal=1).nonzero()
        r['e']=gap(project(r['t'].double()-old,old.double()),r)
        r['a']=r['lp'].softmax(-1)*(r['lq']-r['lp'])
        mass,ent,_=components(r['lp'],r['a'])
        r['f']=(mass+ent).float()
    return rows


@torch.no_grad()
def behavior(model,rows):
    scores=[];effects=[]
    for r in rows:
        lp,d=point(model,r)
        scores.append([float(((2*r['e']-d)*d).mean())]+[
            float((clipped(lp.double()-r['lp'],r[k])-r[k]).sum(-1).mean()) for k in ('a','f')])
        effects.append(d.cpu().numpy())
    return scores,np.concatenate(effects)


@torch.no_grad()
def generate(model,tokenizer,ids):
    dataset=questions('math500')
    try:
        extract,grade=graders()
    except ModuleNotFoundError as exc:
        if exc.name!='math_verify':
            raise
        from pathlib import Path
        graders_dir=next(p for p in (
            Path('/mnt/data5/ForkAudit/bpm-mass-fkl/grader'),
            Path('/mnt/data4/ForkAudit/bpm-mass/grader')) if (p/'math_verify').is_dir())
        sys.path.append(str(graders_dir))
        extract,grade=graders()
    result=[]
    prompts=[tokenizer.apply_chat_template([dict(role='user',content=dataset[i]['problem']+'\n\n'+INSTRUCTION)],add_generation_prompt=True) for i in ids]
    for start in range(0,len(ids),16):
        batch=prompts[start:start+16];width=max(map(len,batch))
        x=torch.full((len(batch),width),tokenizer.pad_token_id,device='cuda',dtype=torch.long)
        mask=torch.zeros_like(x)
        for j,p in enumerate(batch):
            x[j,-len(p):]=torch.tensor(p,device='cuda')
            mask[j,-len(p):]=1
        eos=model.generation_config.eos_token_id
        stops={eos} if isinstance(eos,int) else set(eos)
        y=model.generate(x,attention_mask=mask,do_sample=False,max_new_tokens=1024,pad_token_id=tokenizer.pad_token_id,use_cache=True)
        for i,tokens in zip(ids[start:start+16],y[:,width:].tolist()):
            end=next((n+1 for n,t in enumerate(tokens) if t in stops),len(tokens))
            answer=extract(tokenizer.decode(tokens[:end],skip_special_tokens=True))
            result.append(dict(id=int(i),answer=answer,length=end,cap=end==1024 and tokens[end-1] not in stops,
                               correct=bool(grade(answer,str(dataset[i]['answer'])))))
    return result


def main(mode):
    torch.set_float32_matmul_precision('highest')
    w=Weights(['A','B'])
    model=load_model('Base');tok=AutoTokenizer.from_pretrained(BASE)
    panel=prepare_panel()
    ids=np.sort(np.random.default_rng(20261211).choice(500,32,replace=False))
    outpath=HERE/(mode+'.json')
    out=json.loads(outpath.read_text()) if outpath.exists() else {}
    for arm in ARMS:
        if arm in out:continue
        n=assign(model,w,arm)
        if mode=='panel':
            metrics,effect=behavior(model,panel)
            np.save(CACHE/(arm+'_effects.npy'),effect)
            out[arm]=dict(norm=n,metrics=metrics)
        else:
            if arm in ('nativeA','F'):continue
            out[arm]=dict(norm=n,rows=generate(model,tok,ids))
        tmp=outpath.with_suffix('.tmp')
        tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(outpath)
        print(mode,arm,flush=True)


if __name__=='__main__':
    main(sys.argv[1])

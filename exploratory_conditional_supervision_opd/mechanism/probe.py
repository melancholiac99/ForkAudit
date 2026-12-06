import json
import sys
from pathlib import Path
from collections import defaultdict

import torch
from directions import components,entropy_terms,noise,breaking

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from frozen import ROOT,TABLE
from objective import events,basis_rows,moments,reconstruct,uniform_head,head_reconstruction


def independent():
    from transformers import AutoModelForCausalLM
    rows=torch.load(ROOT/'conditional-feedback/diagnostic.pt',map_location='cpu')
    models=[AutoModelForCausalLM.from_pretrained(ROOT/'selfrl-opd'/n,dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda() for n in ('student','teacher')]
    parts=[]
    for row in rows:
        y=row['answer'].tolist()
        seq=torch.tensor([row['prompt']+y],device='cuda')
        z,t=[model(seq,use_cache=False,logits_to_keep=len(y)+1).logits[0,:-1].float() for model in models]
        ids=z.topk(16).indices
        tail=z.double().softmax(-1).scatter_(-1,ids,0.).norm(dim=-1,keepdim=True)
        parts.append((ids,events(z,ids),events(t,ids),tail))
    return tuple(map(torch.cat,zip(*parts)))


def geometry(x,y):
    return torch.stack((x.square().sum(),y.square().sum(),(x*y).sum(),(x-y).square().sum()))


def summarize(v):
    a,b,d,e=v.tolist()
    return dict(relative_error=(e/a)**.5,norm_ratio=(b/a)**.5,cosine=d/(a*b)**.5 if b else None)


@torch.inference_mode()
def run(which):
    table=torch.load(TABLE,map_location='cuda')
    data=tuple(x.cuda() for x in torch.load(ROOT/'conditional-supervision/B/smoke/diagnostic_input.pt')) if which=='first' else independent()
    out={}
    totals=defaultdict(float)
    checks=defaultdict(float)
    gen=torch.Generator(device='cuda').manual_seed(20261208)
    is_extra=len(sys.argv)>1 and sys.argv[1]=='extra'
    for ix in range(0,len(data[0]),4096):
        ids,lp,t=[x[ix:ix+4096].double() for x in data[:3]]
        lp,t=lp.log_softmax(-1),t.log_softmax(-1)
        tail=data[3][ix:ix+4096] if len(data)==4 else lp[:,16:].exp()
        w=lp[:,:16].softmax(-1)
        rows=basis_rows(table,ids.long(),8)
        m=moments(rows,t)
        fit=reconstruct(uniform_head(lp),rows,m)[0]
        logs={'A':t,'C':fit}
        if not is_extra:
            logs.update(B=reconstruct(lp,rows,m)[0],D=head_reconstruction(lp,t[:,:8],t[:,8:].logsumexp(-1,keepdim=True)))
        else:
            logs['F']=breaking(lp,t,fit,tail,gen)
        ds={arm:l[:,:16]-lp[:,:16] for arm,l in logs.items()}
        h,hc=entropy_terms(lp)
        ds.update(E=ds['C']-hc,without_h=ds['C']-h,entropy=hc)
        aa={arm:w*d for arm,d in ds.items()}
        # Relative differences in log(q_C/r) lie exactly in the basis span plus a common shift.
        log_adjust=fit-uniform_head(lp)
        coef=torch.linalg.lstsq(rows, (log_adjust-log_adjust[:,16:]).unsqueeze(-1)).solution
        rebuilt=(rows@coef).squeeze(-1)[:,:16]+log_adjust[:,16:]+h
        torch.testing.assert_close(rebuilt,ds['C'],atol=2e-8,rtol=1e-10)
        a=aa['A']; c=aa['C']
        g,valid,r,randomized=noise(a,c,lp,gen)
        aa['G']=g
        totals['degenerate']+=(~valid).sum().item()
        totals['random_dot']+=(r*randomized).sum().item()
        totals['random_energy']+=r.square().sum().item()
        def parts(arm):
            return components(aa[arm],lp,tail)
        ga=parts('A')[2]; gc=parts('C')[2]; gg=parts('G')[2]
        for name,x,y in [('norm',gc.norm(dim=-1),gg.norm(dim=-1)),('dot',(gc*ga).sum(-1),(gg*ga).sum(-1)),('error',(gc-ga).norm(dim=-1),(gg-ga).norm(dim=-1)),('mu',c.sum(-1),g.sum(-1)),('E_mu',aa['E'].sum(-1),c.sum(-1))]:
            checks[name]=max(checks[name],(x-y).abs().max().item())
            torch.testing.assert_close(x,y,atol=1e-8,rtol=1e-10)
        i,j=torch.triu_indices(16,16,1,device='cuda')
        pw=w[:,i]*w[:,j]
        for arm,adv in aa.items():
            pairs=dict(zip(('relative','mass','gradient'),zip(parts('A'),parts(arm))))
            if arm in ds:
                d,orig=ds[arm],ds['A']
                for name,x,y in [('feedback',orig,d),('centered',orig-a.sum(-1,keepdim=True),d-adv.sum(-1,keepdim=True))]:
                    pairs[name]=(w.sqrt()*x,w.sqrt()*y)
            for name,(x,y) in pairs.items():
                totals[arm,name]+=geometry(x,y).cpu()
            if arm in logs:
                for name,x,y in [('q_order',t,logs[arm]),('d_order',ds['A'],ds[arm])]:
                    truth=(x[:,i]-x[:,j]).sign()
                    pred=(y[:,i]-y[:,j]).sign()
                    totals[arm,name]+=torch.stack(((pw*(truth==pred)).sum(),pw.sum())).cpu()
                totals[arm,'kl']+=(t.exp()*(t-logs[arm])).sum().item()
                totals[arm,'moment']+=(moments(rows,logs[arm])-m).norm(dim=-1).sum().item()
            gradient=parts(arm)[2][:,:16]
            totals[arm,'rare']+=torch.stack(((gradient.abs()*(w<.001)).sum(),gradient.abs().sum())).cpu()
    for arm in aa:
        stats={key:summarize(v) for (k,key),v in [(x,y) for x,y in totals.items() if isinstance(x,tuple)] if k==arm and key in ('relative','mass','gradient','feedback','centered')}
        for key in ('q_order','d_order','rare'):
            if (arm,key) in totals:
                num,den=totals[arm,key];stats[key]=(num/den).item()
        if arm in logs:
            for key in ('kl','moment'):stats[key]=totals[arm,key]/len(data[0])
        out[arm]=stats
    out.update(n=len(data[0]),max_abs_residual=checks,rank_one_states=totals['degenerate'],residual_noise_cosine=totals['random_dot']/totals['random_energy'])
    (HERE/(('extra_' if is_extra else 'h1_')+which+'.json')).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    for dataset in ('first','independent'):
        run(dataset)

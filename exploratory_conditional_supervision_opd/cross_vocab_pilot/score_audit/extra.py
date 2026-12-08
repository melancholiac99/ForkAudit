"""Explicitly supplementary diagnostics, frozen after the first readout."""
from itertools import combinations
from collections import Counter,defaultdict
import gzip,re
import numpy as np
from build import Build
from score import paths
from summarize import by_q,describe,vector
from shared import *

def word_path(builder,lead,values):
    selected=[]
    for word in values:
        text=lead+word+'.';start=len(lead);end=start+len(word)
        span,=[s for s in builder.segment(text) if s['char_start']<=start and s['char_stop']>=end]
        selected.append((text[:span['char_start']],text[span['char_start']:span['char_stop']],span))
    (h,a,s),(h2,b,t)=selected
    assert h==h2 and s['kind']==t['kind'] and s['stop']-s['start']==t['stop']-t['start']==2
    assert s['teacher_stop']-s['teacher_start']==t['teacher_stop']-t['teacher_start']
    return dict(h=h,right=a,wrong=b,decisive=len(a),m=2,k=s['teacher_stop']-s['teacher_start'],kind=s['kind'])

def build_extra():
    b=Build();official=list(map(json.loads,MATH.read_text().splitlines()))
    old=read(DATA/'design.json');cases=[];msgs={};byid={r['unique_id']:r for r in official}
    for r in official:
        fr=re.findall(r'\\(?:t|d)?frac\{([1-9]\d{0,3})\}\{([1-9]\d{0,3})\}',r['solution'])
        nums=next((x+y for x,y in combinations(fr,2) if len(set(x+y))==4),None)
        if nums is None:continue
        a,bv,c,d=nums;q=r['unique_id']
        for rev,(u,v) in enumerate(((a,c),(bv,d))):
            key=q+f'/role/{rev}'
            msgs[key]=[dict(role='user',content=f'In the displayed fractions {a}/{bv} and {c}/{d}, what role do {u} and {v}, respectively, occupy? Name the role in each fraction as written.')]
            for lead,words in [('Each is a ',('numerator','denominator')),('They are ',('numerators','denominators'))]:
                x=word_path(b,lead,words[::1 if rev==0 else -1])
                assert x['kind']==('mismatch' if lead.startswith('Each') else 'aligned')
                cases.append(dict(panel='role',qid=q,key=key,rev=rev,**x))
    wanted=defaultdict(set);records=defaultdict(list)
    for r in old['rows']:
        if r['panel']=='observed_answer':wanted[r['qid']].add(r['bad'])
    for arm in ('Base','Direct-1','Functional-1','Phi'):
        outs=read(STORE/arm/'generation.json')
        for z,g in zip(outs,read(STORE/arm/'graded.json')['rows']):
            if g['answer'] and str(g['answer']).strip() in wanted[z['id']]:
                records[z['id'],str(g['answer']).strip()].append((z['text'],arm))
    for arm in ('Direct-1','Functional-1'):
        for file in sorted((STORE.parent/'sparse-preference-v1/evaluation'/arm/'math500').glob('*.gz')):
            with gzip.open(file,'rt') as f:
                for line in f:
                    r=json.loads(line);q=official[r['question']]['unique_id']
                    if r['answer'] and r['answer'].strip() in wanted[q]:
                        records[q,r['answer'].strip()].append((r['text'],'historical/'+arm))
    counts=Counter()
    for q,options in wanted.items():
        r=byid[q];good=r['answer'].strip();msg=question(r['problem']);msgs[q]=msg
        p1=len(tokens(b.s,msg));p2=len(tokens(b.t.tok,msg))
        for bad in sorted(options):
            for label,seqs,observed in [('gold_history',[(r['solution'],'official')],good),
                                       ('wrong_history',records[q,bad],bad)]:
                for text,source in seqs:
                    match=list(re.finditer(r'\\boxed\s*\{\s*('+re.escape(observed)+r')\s*\}',text))
                    if not match or match[-1].start()!=text.rfind(r'\boxed'):continue
                    a,e=match[-1].span(1);lead=text[:a];tail=text[e:e+24]
                    if max(len(b.s.encode(lead+observed+tail,add_special_tokens=False))+p1,
                           len(b.t.encode(lead+observed+tail))+p2)>2048:continue
                    item=b.contrast(lead,good,bad,tail)
                    if item:
                        cases.append(dict(panel=label,qid=q,key=q,source=source,**item))
                        counts[label]+=1;break
    save(DATA/'supplement_design.json',dict(rows=cases,messages=msgs))
    print('supplement coverage',Counter(r['panel'] for r in cases),flush=True)
    return cases,msgs

def main(device):
    cases,msgs=build_extra()
    if device=='auto':
        import time,subprocess,os
        idle_prev=set()
        for attempt in range(5):
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            idle={i for i,m,u in (map(int,x.split(',')) for x in raw.splitlines()) if m<500 and u<5}
            if idle & idle_prev:
                os.environ['CUDA_VISIBLE_DEVICES']=str(min(idle & idle_prev))
                device='cuda:0';break
            idle_prev=idle
            time.sleep(5)
        else:
            device='cpu'
    print('scoring device',device,flush=True)
    for key,path in [('q',TEACHER),('p',STUDENT)]:
        from transformers import AutoModelForCausalLM
        net=AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32,attn_implementation='sdpa',
                    trust_remote_code=False,local_files_only=True).to(device).eval().requires_grad_(False)
        tok=tokenizer(path)
        indices=sorted(range(len(cases)),key=lambda i:len(cases[i]['h']))
        for i in range(0,len(indices),4):
            rr=[cases[j] for j in indices[i:i+4]]
            jobs=[j for r in rr for j in paths(tok,key=='q',r,msgs[r['key']])]
            losses=token_nll(net,[j[0] for j in jobs],tok.eos_token_id,device,[(j[1],len(j[0])) for j in jobs])
            for a,r in enumerate(rr):r[key]=float(sum(losses[2*a+1])-sum(losses[2*a]))
        del net
        torch.cuda.empty_cache()
    for r in cases:r['d']=r['q']-r['p']
    save(DATA/'supplement_scores.json',cases)
    tab={}
    for panel,kind in [('role','aligned'),('role','mismatch'),('gold_history',None),('wrong_history',None)]:
        part=[r for r in cases if r['panel']==panel and (kind is None or r['kind']==kind)]
        if not part:continue
        g=by_q(part)
        tab[kind or panel]=dict(pairs=len(part),questions=len(g),scores=describe(list(g.values())))
    if 'aligned' in tab and 'mismatch' in tab:
        a,m=[by_q([r for r in cases if r['panel']=='role' and r['kind']==k]) for k in ['aligned','mismatch']]
        assert a.keys()==m.keys()
        tab['role_interaction']=describe([m[q]-a[q] for q in sorted(a)])
    old=read(DATA/'design.json')['rows'];scores=read(DATA/'scores.json')
    neutral={(r['qid'],r['bad']):{**r,**v} for r,v in zip(old,scores) if r['panel']=='observed_answer'}
    for label in ['gold_history','wrong_history']:
        part=[r for r in cases if r['panel']==label]
        if part:
            matched=[neutral[r['qid'],r['bad']] for r in part]
            tab[label]['same_items_neutral_main_bf16']=describe(list(by_q(matched).values()))
    save(HERE/'supplement_results.json',dict(panels=tab,rows=[{k:r[k] for k in ('panel','qid','key','kind','q','p','d')} for r in cases],
         device=device,dtype='torch.float32',raw_sha256=digest(DATA/'supplement_scores.json')))
    print(tab.keys(),flush=True)
if __name__=='__main__':main('auto')

"""Paired synthetic final-constraint decision task. No generation or gradients."""
import argparse
import hashlib
import importlib.util
import json
import random
from collections import defaultdict
from pathlib import Path
import torch
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
FAMILIES=('affine','quadratic','remainder','bound')
MODELS=('B','R@100','R@200')


def save(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def cases():
    rng=random.Random(20261201)
    result=[]
    for family in FAMILIES:
        seen=set()
        while len(seen)<25:
            x=rng.randint(12,84)
            a,b=rng.randint(2,8),rng.randint(2,12)
            modulus=rng.choice((5,7,11,13))
            delta=rng.choice((-2,-1,1,2))
            neighbor=x+delta
            def value(v):
                if family=='quadratic':return v*v+a*v+b
                return (a*v+b)%modulus if family=='remainder' else a*v+b
            v=value(x)
            if family=='bound':
                op=rng.choice(('<=','>='))
                sign=1 if op=='<=' else -1
                good,bad=v+sign,v-sign
                neighbor=x-sign
            else:
                op='='
                good,bad=v,value(neighbor)
            satisfies=lambda actual,required: (actual==required if op=='=' else
                                              actual<=required if op=='<=' else actual>=required)
            if not satisfies(value(neighbor),bad) or satisfies(v,bad):continue
            assert satisfies(v,good) and 1<=x<=99 and 1<=neighbor<=99
            expression=f'{a}*x + {b}'
            if family=='quadratic':expression=f'x^2 + {a}*x + {b}'
            if family=='remainder':expression=f'({expression}) mod {modulus}'
            key=(expression,x,op,good,bad)
            if key in seen:continue
            seen.add(key)
            result.append(dict(id=len(result),family=family,x=x,expr=expression,op=op,
                               support=good,refute=bad,value=v))
    assert len(result)==100
    return result


def prompt(c,polarity,shown,first):
    actions=[first,'Reject' if first=='Keep' else 'Keep']
    lines=['Decide whether to keep the current candidate or reject it.',
           'Preliminary constraints: x is an integer and 1 <= x <= 99.',
           f"Current candidate: x = {c['x']}.",
           f"Final constraint: {c['expr']} {c['op']} {c[polarity]}."]
    if shown:
        lines.append(f"Calculation at the candidate: {c['expr'].replace('x',str(c['x']))} = {c['value']}.")
    lines+=['A. '+actions[0],'B. '+actions[1],'Answer with just A or B.']
    return '\n'.join(lines)


@torch.inference_mode()
def run(data):
    spec=importlib.util.spec_from_file_location('frozen',HERE.parent/'r_finite_probe/probe.py')
    frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
    model,base,hashes=frozen.actors('cuda')
    tok=AutoTokenizer.from_pretrained(frozen.ROOT/'models/Qwen3-1.7B',local_files_only=True)
    choices=[tok.encode(s,add_special_tokens=False) for s in ('A','B')]
    assert all(len(a)==1 for a in choices) and choices[0]!=choices[1]
    choice_ids=[a[0] for a in choices]
    groups=defaultdict(list)
    for c in data:
        for shown in (False,True):
            for pol in ('support','refute'):
                for first in ('Keep','Reject'):
                    msg=prompt(c,pol,shown,first)
                    text=tok.apply_chat_template([dict(role='user',content=msg)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    ids=tok.encode(text,add_special_tokens=False)
                    for symbol,choice in zip(('A','B'),choice_ids):
                        assert tok.encode(text+symbol,add_special_tokens=False)==ids+[choice]
                    meta=dict(id=c['id'],family=c['family'],shown=shown,polarity=pol,first=first,
                              prompt_sha256=hashlib.sha256(text.encode()).hexdigest())
                    groups[len(ids)].append((ids,meta))
    assert sum(map(len,groups.values()))==800
    save(HERE/'identity.json',dict(adapters=hashes,choice_ids=choice_ids,case_sha256=frozen.sha(HERE/'cases.json'),
                                  chat_template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest()))
    for name in MODELS:
        if name!='B':model.set_adapter('step'+name.split('@')[1])
        from contextlib import nullcontext
        with (model.disable_adapter() if name=='B' else nullcontext()):
            output=[]
            for batch in groups.values():
                for j in range(0,len(batch),16):
                    part=batch[j:j+16]
                    tokens=torch.tensor([ids for ids,_ in part],device='cuda')
                    h=base.model(tokens,use_cache=False).last_hidden_state[:,-1]
                    logits=base.lm_head(h).float()
                    ab=logits[:,choice_ids]
                    mass=(ab.logsumexp(-1)-logits.logsumexp(-1)).exp()
                    for (_,meta),scores,total in zip(part,ab.tolist(),mass.tolist()):
                        f=(scores[1]-scores[0])*(1 if meta['first']=='Keep' else -1)
                        output.append(dict(**meta,model=name,choice_mass=total,logit_A=scores[0],logit_B=scores[1],f=f))
        save(HERE/f'scores-{name}.json',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    data=cases()
    if args.prepare:save(HERE/'cases.json',data)
    else:
        assert data==json.loads((HERE/'cases.json').read_text())
        run(data)

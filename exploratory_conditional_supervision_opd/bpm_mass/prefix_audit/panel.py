import bisect
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from common import ROOT, STUDENT, TEACHER, data, design, eval_msg, hash_ids, save, template

ARMS = ('BPM','Mass','Strict')
MODELS = ('Base',*ARMS,'Teacher')
WORK = ROOT/'prefix-audit'


def first_repeat(ids):
    found = []
    for period in range(1,97):
        need = (max(3,math.ceil(48/period))-1)*period
        run = 0
        for pos in range(period,len(ids)):
            run = run+1 if ids[pos]==ids[pos-period] else 0
            if run==need:
                found.append((pos-need+1,period))
                break
    return min(found) if found else None


def last_box(ids, surfaces):
    pieces = [surfaces[t] for t in ids]
    text = b''.join(pieces)
    offset = text.rfind(b'\\boxed{')
    while offset>=0:
        depth = 1
        for i in range(offset+7,len(text)):
            depth += (text[i]==123)-(text[i]==125)
            if depth==0:
                if text[offset+7:i].strip():
                    from itertools import accumulate
                    return bisect.bisect_left(list(accumulate(map(len,pieces))),i+1)+1
                break
        offset=text.rfind(b'\\boxed{',0,offset)
    return None


def lcp(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


def make():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(STUDENT,local_files_only=True)
    _,surfaces=design.surfaces()
    _,qs=data()
    prompts=[template(tok,eval_msg(q)) for q in qs]
    ids=[q['unique_id'] for q in qs]
    stops=set(design.read(STUDENT/'generation_config.json')['eos_token_id'])
    outputs={}; cohorts={}
    for arm in MODELS[:-1]:
        file=ROOT/'engine/Base-eval.out.json' if arm=='Base' else ROOT/arm/'evaluation.json'
        archive=design.read(file)
        assert archive['prompt_hash']==hash_ids(prompts)
        rows=archive['rows']
        assert [r['id'] for r in rows]==ids
        outputs[arm]=rows
        if arm!='Base':
            switched=[i for i in range(len(qs)) if outputs['Base'][i]['reason']=='stop' and rows[i]['reason']=='length']
            common=[lcp(outputs['Base'][i]['ids'],rows[i]['ids']) for i in switched]
            cohorts[arm]=dict(n=len(switched),median_shared_output_tokens=statistics.median(common),
                              diverged_before_base_stop=sum(n<len(outputs['Base'][i]['ids'])-1 for n,i in zip(common,switched)))
    basegrade=design.read(ROOT/'Base/graded.json')
    groups={};points=[];cases=[]
    for group,reason in [('failure','length'),('control','stop')]:
        pool=[i for i,q in enumerate(qs) if outputs['Base'][i]['reason']=='stop' and not basegrade[i]['missing']
              and all(outputs[a][i]['reason']==reason for a in ARMS)]
        chosen=sorted(pool,key=lambda i:hashlib.sha256(('stop-prefix-v1|'+ids[i]).encode()).digest())[:8]
        groups[group]=dict(eligible=len(pool),indices=chosen)
        assert len(chosen)==8
        for i in chosen:
            base=outputs['Base'][i]['ids']
            assert base[-1] in stops
            def add(source,site,seq,end,models,period=None):
                assert 0<end<len(seq) and all(t in surfaces for t in seq[:end])
                points.append(dict(index=i,id=ids[i],group=group,source=source,site=site,end=end,
                                   models=models,actual=seq[end],period=period,prefix=seq[:end],
                                   observed_bytes=b''.join(surfaces.get(t,b'') for t in seq[end:end+12]).hex()))
            end=last_box(base[:-1],surfaces)
            assert end is not None
            add('Base','base_box',base,end,MODELS);add('Base','base_stop',base,len(base)-1,MODELS)
            if group=='control':continue
            for arm in ARMS:
                seq=outputs[arm][i]['ids']; det=first_repeat(seq)
                case=dict(index=i,id=ids[i],arm=arm,lcp=lcp(base,seq),detected=bool(det))
                if det:
                    pos,period=det; box=last_box(seq[:pos],surfaces)
                    models=['Base',arm,'Teacher']
                    add(arm,'repeat',seq,pos,models,period)
                    if box:add(arm,'own_box',seq,box,models)
                    case.update(repeat_start=pos,period=period,boxed_before=bool(box),
                                block=tok.decode(seq[pos:pos+period],clean_up_tokenization_spaces=False))
                cases.append(case)
    save(WORK/'points.json',points)
    save(HERE/'panel.json',dict(groups=groups,cohorts=cohorts,cases=cases,
        sites=[{k:v for k,v in x.items() if k not in ('prefix','observed_bytes')}|
               {'prefix_sha256':hash_ids(x['prefix'])} for x in points]))
    print(groups,cohorts)
    from collections import Counter
    print(Counter(p['site'] for p in points))

if __name__=='__main__':
    make()

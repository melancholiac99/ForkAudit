"""Independently validate numerical alternatives and group structure from the saved design."""
import re
import gzip
from collections import Counter,defaultdict
from fractions import Fraction
from shared import *

OPS={'+':lambda a,b:a+b,'-':lambda a,b:a-b,'*':lambda a,b:a*b,'/':lambda a,b:a/b}
RX=re.compile(r'(?=(?<![\d-])(-?\d+)\s*(\\times|\\cdot|\\div|[+*/×÷-])\s*(-?\d+)\s*=\s*(-?\d+))')

def main():
    z=read(DATA/'design.json')
    old={r['unique_id']:r['answer'] for r in map(json.loads,MATH.read_text().splitlines())}
    s=tokenizer(STUDENT)
    counts=Counter();cutoff=[];formatted=defaultdict(list)
    for i,r in enumerate(z['rows']):
        true,false=[r['h']+r[k] for k in ['right','wrong']]
        assert r['good']!=r['bad'] and int(r['good'])!=int(r['bad'])
        if 'arith' in r['panel']:
            point=next(j for j,(a,b) in enumerate(zip(true,false)) if a!=b)
            for txt,expected in ((true,True),(false,False)):
                m,=[m for m in RX.finditer(txt) if m.start(4)<=point<m.end(4)]
                a,b=Fraction(m[1]),Fraction(m[3])
                op={r'\times':'*',r'\cdot':'*','×':'*',r'\div':'/','÷':'/'}.get(m[2],m[2])
                assert (OPS[op](a,b)==int(m[4]))==expected
            if len(s.encode(true,add_special_tokens=False))>=512:cutoff.append(i)
        else:
            assert int(old[r['qid']])==int(r['good'])
            if r['panel']=='format':formatted[r['qid']].append(r)
        counts[r['panel']]+=1
    for a,b in formatted.values():
        assert a['kind']!=b['kind'] and a['h']==b['h'] and a['m']==b['m']
        assert a['good']==b['good'] and a['bad']==b['bad']
    math_ids={r['unique_id']:i for i,r in enumerate(map(json.loads,MATH.read_text().splitlines()))}
    for i in cutoff:
        r=z['rows'][i];idx=math_ids[r['qid']];full=r['h']+r['right']
        arm=r['source'].split('/')[1]
        path=STORE.parent/'sparse-preference-v1/evaluation'/arm/'math500'/f'{idx%4}.jsonl.gz'
        with gzip.open(path,'rt') as stream:
            tails=[x['text'][len(full):] for x in map(json.loads,stream) if x['question']==idx and x['text'].startswith(full)]
        assert tails and all(not tail[:1].isdigit() for tail in tails)
    save(HERE/'labels_verified.json',dict(verified=dict(counts),full_source_checked_at_cutoff=cutoff,
                                      same_history_format_questions=len(formatted)))
if __name__=='__main__':main()

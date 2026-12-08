"""Build score-blind comparisons from mathematical labels and lossless token boundaries."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
import gzip
import hashlib
import re

import pyarrow.parquet as pq
from shared import *

INTEGER=re.compile(r'-?(?:0|[1-9][0-9]*)\Z')
EQUATION=re.compile(r'(?:^|\$|\\\[|\\\(|=|\n)\s*'
 r'(?P<a>-?\d{1,4})\s*(?P<op>\\times|\\cdot|\\div|[+*/×÷-])\s*(?P<b>-?\d{1,4})'
 r'\s*=\s*(?P<n>-?(?:0|[1-9]\d{0,7}))(?=\s*(?:\$|\\\)|\\\]|,|;|\.(?!\d)|$))')
LEADS=['The answer is ','The final answer is ','Therefore, ','Answer: ']
WRAPS=[('$','$. '),('$','$'),(r'$\boxed{','}$.'),(r'$\boxed{','}$'),(r'\(',r'\).'),
       (r'\[',r'\].'),('','.'),('','\n'),(r'\boxed{','}.')]
WRAPS += [('$','$\n'),('$','$\n\n'),('','.\n'),('','.\n\n')]
NATURAL=r'The final answer is $\boxed{'
TAIL='}$.'

def solve(m):
    a,b=int(m['a']),int(m['b'])
    if m['op']=='+':return a+b
    if m['op']=='-':return a-b
    if m['op'] in ('*','×',r'\cdot',r'\times'):return a*b
    return Fraction(a,b) if b else None

def foil(key,good):
    digit=int(good[-1]); direction=1 if hashlib.sha256(key.encode()).digest()[0]%2 else -1
    options=[d for d in (digit+direction,digit-direction) if 0<=d<=9]
    for d in options:
        candidate=good[:-1]+str(d)
        if INTEGER.fullmatch(candidate) and candidate!='-0':return candidate
    raise ValueError(good)

class Build:
    def __init__(self):
        self.s=tokenizer(STUDENT);self.t=SpanCodec(tokenizer(TEACHER))
        self.rows=[];self.count=Counter();self.seen=set();self.sources={}
        self.msgs={}

    @lru_cache(maxsize=1024)
    def segment(self,text):
        si=self.s.encode(text,add_special_tokens=False)
        decoded,ti,sp=common_segments(self.s,self.t,si)
        if decoded!=text:return []
        return sp

    @lru_cache(maxsize=4096)
    def contrast(self,lead,good,bad,tail):
        if len(good)!=len(bad) or good==bad:return None
        diff=[i+len(lead) for i,(x,y) in enumerate(zip(good,bad)) if x!=y]
        paths=[]
        for choice in (good,bad):
            text=lead+choice+tail
            candidates=[z for z in self.segment(text) if z['char_start']<=min(diff) and z['char_stop']>max(diff)]
            if not candidates:return None
            paths.append(candidates[0])
        u,v=paths
        if any(u[k]!=v[k] for k in ('start','stop','teacher_start','teacher_stop','char_start','char_stop','kind','severity','bytes')):
            return None
        a,b=u['char_start'],u['char_stop']
        text=lead+good+tail;wrong=lead+bad+tail
        assert text[:a]==wrong[:a] and text[b:]==wrong[b:]
        # Check both scoring paths can be reconstructed using just the history and the span.
        for full in (text,wrong):
            si=self.s.encode(full,add_special_tokens=False);ti=self.t.native(full)
            if (self.s.encode(full[:a],add_special_tokens=False)!=si[:u['start']] or
                self.s.encode(full[:b],add_special_tokens=False)!=si[:u['stop']] or
                self.t.native(full[:a])!=ti[:u['teacher_start']] or
                self.t.native(full[:b])!=ti[:u['teacher_stop']]):return None
        return dict(h=text[:a],right=text[a:b],wrong=wrong[a:b],good=good,bad=bad,
                    m=u['stop']-u['start'],k=u['teacher_stop']-u['teacher_start'],bytes=u['bytes'],
                    kind=u['kind'],severity=u['severity'],decisive=max(diff)+1-a)

    def add(self,panel,qid,row,source):
        key=(panel,qid,row['h'],row['right'],row['wrong'])
        if key not in self.seen:
            self.rows.append(dict(panel=panel,qid=qid,source=source,**row))
            self.seen.add(key)

    def arithmetic(self,qid,text,source):
        ids=self.s.encode(text,add_special_tokens=False)[:512]
        text=self.s.decode(ids,clean_up_tokenization_spaces=False)
        for match in EQUATION.finditer(text):
            value=solve(match)
            if value is None or int(value)!=value:continue
            good=str(int(value));written=match['n'];a,b=match.span('n')
            if written=='-0':continue
            label='arith_observed_error' if good!=written else 'arith_counterfactual'
            if source.startswith('historical/'):
                label='historical_'+label
            self.count[label+'_found']+=1
            bad=written if good!=written else foil(qid+'|'+text[:a],good)
            row=self.contrast(text[:a],good,bad,text[b:])
            if row:self.add(label,qid,row,source)

    def formats(self,qid,good):
        bad=foil(qid,good)
        bank=[]
        for lead in LEADS:
            for pre,post in WRAPS:
                r=self.contrast(lead+pre,good,bad,post)
                if r:bank.append(r)
        candidates=[]
        for a in bank:
            for m in bank:
                if a['kind']!='aligned' or m['kind']!='mismatch' or a['m']!=m['m'] or abs(a['bytes']-m['bytes'])>2:continue
                same=a['h']==m['h'] and a['right'][:a['decisive']]==m['right'][:m['decisive']]
                candidates.append(((not same,abs(a['bytes']-m['bytes'])),a,m))
        if candidates:
            _,a,m=min(candidates,key=lambda z:z[0])
            for r in (a,m): self.add('format',qid,r,'MATH500 official integer')
        else:self.count['format_unmatched']+=1

    def main(self):
        official=list(map(json.loads,MATH.read_text().splitlines()))
        assert digest(MATH)==read(PILOT/'gold_manifest.json')['source_sha256']
        self.sources[str(MATH)]=digest(MATH)
        truths={r['unique_id']:r['answer'].strip() for r in official}
        for r in official:
            q=r['unique_id'];self.msgs[q]=question(r['problem'])
            self.arithmetic(q,r['solution'],'official')
            if INTEGER.fullmatch(truths[q]):self.formats(q,truths[q])
        self.segment.cache_clear()
        wrongs=defaultdict(set)
        def submitted(q,ans,source):
            gold=truths[q]
            if INTEGER.fullmatch(gold) and ans is not None and INTEGER.fullmatch(ans.strip()) and int(ans)!=int(gold):
                wrongs[q].add((ans.strip(),source))
        for arm in ('Base','Direct-1','Functional-1','Phi'):
            outputs=read(STORE/arm/'generation.json')
            grades=read(STORE/arm/'graded.json')['rows']
            for out,g in zip(outputs,grades,strict=True):
                assert out['id']==g['id'] and out['gold'].strip()==truths[out['id']]
                self.arithmetic(g['id'],out['text'],arm)
                submitted(g['id'],g['answer'],arm)
        train=pq.read_table(BASE/'train.parquet',columns=['prompt'])['prompt'].to_pylist()[:32]
        for arm in ('Direct-1','Functional-1'):
            for step in read(STORE/arm/'steps.json'):
                for j,ids in enumerate(step['replies']):
                    n=(step['step']-1)*4+j;q='DAPO/'+str(n)
                    self.msgs[q]=train[n];self.arithmetic(q,self.s.decode(ids,clean_up_tokenization_spaces=False),arm+'/train')
        root=STORE.parent/'sparse-preference-v1/evaluation'
        for arm in ('Direct-1','Functional-1'):
            for p in sorted((root/arm/'math500').glob('*.jsonl.gz')):
                h=digest(p);assert h==read(p.with_suffix('.receipt.json'))['sha256'];self.sources[str(p)]=h
                with gzip.open(p,'rt') as f:
                    for line in f:
                        r=json.loads(line);qid=official[r['question']]['unique_id']
                        submitted(qid,r['answer'],'historical/'+arm)
                        self.arithmetic(qid,self.s.decode(r['ids'][:512],clean_up_tokenization_spaces=False),'historical/'+arm)
        for q,values in wrongs.items():
            for bad,source in sorted(values):
                if bad.startswith('-')!=truths[q].startswith('-'):continue
                row=self.contrast(NATURAL,truths[q],bad,TAIL)
                if row:self.add('observed_answer',q,row,source)
        save(DATA/'design.json',dict(rows=self.rows,messages={q:self.msgs[q] for q in {r['qid'] for r in self.rows}}))
        save(HERE/'design_manifest.json',dict(raw_sha256=digest(DATA/'design.json'),sources=self.sources,
            found=dict(self.count),explicit_wrong_integer_questions=len(wrongs),
            panels={p:dict(Counter(r['kind'] for r in self.rows if r['panel']==p)) for p in sorted({r['panel'] for r in self.rows})}))
        print(read(HERE/'design_manifest.json')['panels'],flush=True)

if __name__=='__main__': Build().main()

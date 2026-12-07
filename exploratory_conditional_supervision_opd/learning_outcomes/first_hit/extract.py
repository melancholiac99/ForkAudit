import ast
import bisect
import gzip
import hashlib
import json
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
from math_verify import parse,verify
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
VOL=Path('/mnt/data3/ForkAudit/fork-branched-opd')
SHORT=VOL/'short-prefix-opd'
ARMS={'Base':(SHORT,'B0'),'A':(SHORT,'short50'),'Functional':(VOL/'functional-only','Functional-only'),
      'C':(VOL/'conditional-supervision','C'),'G':(VOL/'conditional-mechanism','G'),'E':(VOL/'conditional-mechanism','E')}
GRADER=Path('/mnt/data/ForkAudit/math-opsd/source/eval/evaluate_math.py')
REV='20bfdd81f9169f585b23b356c513f82ec584d5ee'
PREFIX='exploratory_math_opsd/evidence/'


def select(src,names,ns):
    nodes=[n for n in ast.parse(src).body if getattr(n,'name',None) in names or
           isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None) in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'historical','exec'),ns)
    return SimpleNamespace(**{k:ns[k] for k in names})


def historic(file):
    return subprocess.check_output(['git','show',REV+':'+PREFIX+file],cwd=HERE,text=True)


def init():
    global events,tok,grade,golds
    org=select(historic('reasoning_organization/analyze.py'),['CUE','VALUE','first','box'],{'re':re})
    grade=lru_cache(32768)(select(GRADER.read_text(),['grade_answer'],{'parse':parse,'verify':verify}).grade_answer)
    events=select(historic('trajectory_audit/lambda_efficiency/measure.py'),['events'],
                  dict(org=org,cap=SimpleNamespace(grade=grade),re=re,bisect=bisect)).events
    tok=Tokenizer.from_file(str(VOL/'selfrl-opd/student/tokenizer.json'))
    golds={t:[str(r['answer']) for r in pq.read_table(next((Path('/mnt/data/ForkAudit/math-opsd/datasets')/t/'data').glob('*.parquet'))).to_pylist()] for t in ('aime24','aime25')}
    golds['math500']=[str(json.loads(x)['answer']) for x in Path('/mnt/data2/ForkAudit/math-opsd/math500/test.jsonl').read_text().splitlines()]


def scan(job):
    arm,task,lane=job
    root,state=ARMS[arm]
    path=root/'evaluation'/state/task/f'{lane}.jsonl.gz'
    receipt=json.loads(path.with_suffix('.receipt.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['sha256']
    assert receipt['grader_sha256']==hashlib.sha256(GRADER.read_bytes()).hexdigest()
    out=[]
    with gzip.open(path,'rt') as f:
        for line in f:
            v=json.loads(line)
            q,j=v['question'],v['sample']
            text=v['text']
            # Using [1,2,...] as token end offsets returns exact character ends.
            stream,_=events(text,range(1,len(text)+1),golds[task][q])
            right=next((a for a in stream if a[2]),None)
            hit=None
            snippet=None
            if right:
                end,val,_=right
                ids=v['ids']
                # Bracket exact first token prefix containing the complete matched text.
                # BPE decoding can leave a replacement character at an incomplete UTF-8 boundary.
                prefix=text[:end]
                lo,hi=0,len(ids)
                assert tok.decode(ids).startswith(prefix),(arm,task,q,j)
                while hi-lo>1:
                    mid=(hi+lo)//2
                    if tok.decode(ids[:mid]).startswith(prefix):hi=mid
                    else:lo=mid
                hit=hi
                snippet=text[max(0,end-250):end]+' ⟦END⟧ '+text[end:end+130]
            fallback=hit is None and bool(v['correct'])
            out.append(dict(arm=arm,task=task,q=q,j=j,hit= v['length'] if fallback else hit,
                            correct=bool(v['correct']),missing=not v['answer'],fallback=fallback,
                            snippet=snippet,candidate=right[1] if right else None))
    assert len(out)==receipt['rows']
    return out


if __name__=='__main__':
    jobs=[(a,t,i) for a in ARMS for t in ('aime24','aime25','math500') for i in range(4)]
    with ProcessPoolExecutor(max_workers=16,initializer=init) as pool:
        with gzip.open(HERE/'events.partial.gz','wt') as out:
            for rows in pool.map(scan,jobs):
                for row in rows:print(json.dumps(row,ensure_ascii=False),file=out)
    (HERE/'events.partial.gz').replace(HERE/'events.jsonl.gz')

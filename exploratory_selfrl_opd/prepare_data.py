"""Build answer-free, source-ordered train and held-out prompts; audit test overlap."""
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from assets import ROOT

BENCH = Path("/mnt/data/ForkAudit/math-opsd/datasets")
MATH = Path("/mnt/data2/ForkAudit/math-opsd/math500/test.jsonl")
PREFIX = 'Solve the following math problem step by step. The last line of your response should be of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n'
SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'

def digest(s): return hashlib.sha256(s.encode()).hexdigest()

def norm(text):
    return ' '.join(re.findall(r'[\w]+|[^\w\s]',unicodedata.normalize('NFKC',text).casefold()))

def grams(s):
    words=s.split()
    return set(zip(*(words[i:] for i in range(5))))

def main():
    tests=[]
    files=[next((BENCH/d/'data').glob('*.parquet')) for d in ('aime24','aime25','hmmt25')]+[MATH]
    for f,expected in zip(files,[30,30,30,500]):
        questions = ([json.loads(l)['problem'] for l in f.read_text().splitlines()] if f==MATH
                     else pq.read_table(f,columns=['problem']).column('problem').to_pylist())
        assert len(questions)==expected
        tests.extend(norm(s) for s in questions)
    sets=[grams(s) for s in tests]
    lookup=defaultdict(list)
    for i,gs in enumerate(sets):
        for g in gs: lookup[g].append(i)
    tok=AutoTokenizer.from_pretrained(ROOT/'student',local_files_only=True)
    src=pq.ParquetFile(ROOT/'data/data/dapo-math-17k.parquet')
    rows={}
    for batch in src.iter_batches(batch_size=4096,columns=['prompt']):
        for messages in batch.column(0).to_pylist():
            assert len(messages)==1 and messages[0]['role']=='user'
            text=messages[0]['content']
            rows[text]=rows.get(text,0)+1
    kept=[]; excluded=[]; seen=set()
    for i,(text,count) in enumerate(rows.items()):
        assert text.startswith(PREFIX) and text.endswith(SUFFIX)
        body=norm(text[len(PREFIX):-len(SUFFIX)])
        gs=grams(body)
        hits=Counter(k for g in gs for k in lookup.get(g,()))
        matches=[k for k,n in hits.items() if n/(len(gs)+len(sets[k])-n)>=.65 or
                 (min(len(gs),len(sets[k]))>=25 and n/min(len(gs),len(sets[k]))>=.85)]
        why='test overlap' if body in tests or matches else 'duplicate' if body in seen else ''
        seen.add(body)
        msg=[{'role':'user','content':text}]
        if not why and len(tok.apply_chat_template(msg,add_generation_prompt=True))>1024: why='prompt length'
        if why: excluded.append(dict(index=i,reason=why,test_indices=matches,sha256=digest(text)))
        else: kept.append(dict(prompt=msg,data_source='dapo',extra_info={'index':i}))
    probe=set(np.random.default_rng(42).choice(len(kept),100,replace=False).tolist())
    for name,items in [('train',[r for i,r in enumerate(kept) if i not in probe]),('probe',[r for i,r in enumerate(kept) if i in probe])]:
        pq.write_table(pa.Table.from_pylist(items),ROOT/(name+'.parquet'))
    out=dict(source_rows=src.metadata.num_rows,unique_raw_prompts=len(rows),multiplicities=dict(Counter(rows.values())),
             training=len(kept)-len(probe),probe_count=len(probe),probe_ids=[kept[i]['extra_info']['index'] for i in sorted(probe)],
             excluded_counts=dict(Counter(r['reason'] for r in excluded)),excluded=excluded,
             test_files={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
             parquet_sha256={name:hashlib.sha256((ROOT/(name+'.parquet')).read_bytes()).hexdigest() for name in ('train','probe')})
    Path(__file__).with_name('data_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v for k,v in out.items() if k in ('training','probe_count','unique_raw_prompts','source_rows','excluded_counts')})
if __name__=='__main__': main()

from pathlib import Path
import json,re,hashlib,unicodedata
import numpy as np,pyarrow.parquet as pq,pyarrow as pa
from transformers import AutoTokenizer
root=Path('/root/data/forkaudit')
dataset=root/'src/Rethinking-OPD/datasets'
path=dataset/'dapo-math-17k.parquet'
tab=pq.read_table(path)
rows=tab.to_pylist()
tok=AutoTokenizer.from_pretrained(root/'assets/models/Qwen3-1.7B-boot',local_files_only=True)
aime=pq.read_table(dataset/'test_data/AIME24/test.parquet').to_pylist()+pq.read_table('../eval-step10/aime25.parquet').to_pylist()
def key(r):
    text=r['prompt'][0]['content'].split(' Please reason step by step')[0]
    if 'Solve the following math problem' in text[:60]:text=text.split('\n\n',1)[-1].split('\n\nRemember to put')[0]
    return re.sub(r'[^a-z0-9]','',unicodedata.normalize('NFKC',text).lower())
def grams(s):return {s[i:i+12] for i in range(len(s)-11)}
def qid(r):return r['extra_info']['index']
ban={key(r) for r in rows[:8192]+aime}
words=set().union(*(grams(k) for k in ban))
used={qid(r) for r in rows[:8192]+aime}
for f in Path('../..').glob('*/eval-step*/panel.json'):
    used.update(x['qid'] for x in json.loads(f.read_text()))
pool=[]
for i,r in enumerate(rows[8192:],8192):
    k=key(r)
    if qid(r) in used or k in ban or len(k)<24:continue
    pool.append(i)
rng=np.random.default_rng(42)
picks=[]
for i in rng.permutation(pool).tolist():
    r=rows[i];k=key(r);gs=grams(k)
    if k in ban or qid(r) in used or len(gs&words)>.65*len(gs):continue
    ids=tok.apply_chat_template(r['prompt'],tokenize=True,enable_thinking=False,add_generation_prompt=True)
    if len(ids)>1024:continue
    picks.append(dict(index=i,question=qid(r),fold='AB'[len(picks)//64],prompt=ids))
    ban.add(k);used.add(qid(r));words.update(gs)
    if len(picks)==128:break
assert len(picks)==len({tuple(r['prompt']) for r in picks})==128
assert len(rows)==17917
pq.write_table(tab.take(pa.array([x['index'] for x in picks])), 'new.parquet')
Path('pool.json').write_text(json.dumps(dict(seed=42,excluded_initial_rows=8192,dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),picks=picks),indent=None)+'\n')
print('selected',len(picks),len(pool),min(p['index'] for p in picks),max(len(p['prompt']) for p in picks))

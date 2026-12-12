import hashlib
import re
import unicodedata

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer
from pathlib import Path
from common import BASE, HERE, TRAIN, WORK, json, save

def canonical(text):
    return ''.join(c for c in unicodedata.normalize('NFKC',text).lower() if c.isalnum())
def problem(r):
    return r['prompt'][0]['content'].split('\n\n',1)[-1]
WORK.mkdir(exist_ok=True)
data=pq.read_table(BASE/'train.parquet').to_pylist()
tokenizer=AutoTokenizer.from_pretrained(BASE/'student')
ids=set()
for path in ['calibration.pt','diagnostic.pt']:
    ids.update(str(x['qid']) for x in torch.load(BASE.parent/'conditional-feedback'/path,weights_only=False))
ids.update(str(x['extra_info']['index']) for x in pq.read_table(BASE/'probe.parquet').to_pylist())
ids.update(x['qid'] for x in json.loads((WORK.parent/'long-response/batch-scale-v1/split.json').read_text()))
aime=[]
for y in ['aime24','aime25']:
    path=next((Path('/mnt/data/ForkAudit/math-opsd/datasets')/y/'data').glob('*.parquet'))
    aime.extend(canonical(x['problem']) for x in pq.read_table(path).to_pylist())
cursor=torch.load(TRAIN/'checkpoints/global_step_50/data.pt',weights_only=False)['_snapshot']['_main_snapshot']['_sampler_iter_state']['samples_yielded']
assert cursor==3200 and 'data.shuffle=False' in json.loads((TRAIN/'config.json').read_text())['argv']
consumed=set()
candidates=[]
for i,r in enumerate(data):
    tok=tokenizer.apply_chat_template(r['prompt'],add_generation_prompt=True)
    if len(tok)>1024:continue
    key=canonical(problem(r))
    q=str(r['extra_info']['index'])
    if cursor:
        consumed.add(key)
        cursor-=1
    else:
        if q in ids or key in consumed or any(a in key or key in a for a in aime):continue
        candidates.append((i,q,key,tok))
seen=set();bank=[]
for index in np.random.default_rng(42).permutation(len(candidates)):
    i,q,key,tok=candidates[index]
    if key in seen or q in ids:continue
    seen.add(key);ids.add(q)
    bank.append(dict(qid=q,index=i,prompt=tok,fold='A' if len(bank)<64 else 'B',prompt_sha256=hashlib.sha256(bytes(str(tok),'utf8')).hexdigest()))
    if len(bank)==128:break
assert len(bank)==128 and not seen&consumed
save(WORK/'panel.json',bank)
save(HERE/'panel_ids.json',[{k:v for k,v in row.items() if k!='prompt'} for row in bank])

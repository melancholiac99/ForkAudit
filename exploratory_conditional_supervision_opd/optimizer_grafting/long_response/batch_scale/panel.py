"""Select one reproducible prompt split; draw one Base response per train prompt."""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import BASE, ROOT

OUT = ROOT / 'batch-scale-v1'
OUT.mkdir(exist_ok=True)
held = json.loads((ROOT / '8192/panel.json').read_text())
assert len(held) == 32
tok = AutoTokenizer.from_pretrained(BASE / 'student')
rows = pq.read_table(BASE / 'train.parquet').to_pylist()
seen = {tuple(x['prompt']) for x in held}
ids = {str(x['qid']) for x in held}
bank = []
for idx in np.random.default_rng(7128).permutation(len(rows)):
    row = rows[idx]
    p = tok.apply_chat_template(row['prompt'], add_generation_prompt=True)
    q = str(row['extra_info']['index'])
    if tuple(p) in seen or q in ids or len(p) > 1024:
        continue
    ids.add(q)
    seen.add(tuple(p))
    bank.append(dict(qid=q, prompt=p))
    if len(bank) == 128:
        break
assert len(bank) == 128
def write(name, obj):
    path = OUT / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)
if __name__ == '__main__':
    write('split.json', bank)
    if 'generate' in sys.argv:
        from vllm import LLM, SamplingParams
        llm = LLM(model=str(BASE/'student'), dtype='bfloat16', max_model_len=9216,
                  seed=42, gpu_memory_utilization=.8, tensor_parallel_size=1)
        res = llm.generate([dict(prompt_token_ids=r['prompt']) for r in bank],
                           [SamplingParams(temperature=1., top_p=1., top_k=-1,
                                           seed=71000+i, max_tokens=8192) for i in range(128)])
        write('train.json', [dict(**r, answer=list(z.outputs[0].token_ids))
                             for r,z in zip(bank,res,strict=True)])

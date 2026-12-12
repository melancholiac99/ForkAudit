"""Check paired replay arithmetic and hash the archived inputs without modifying them."""
import hashlib
import math
from pathlib import Path
import numpy as np
from common import HERE, BASE, TRAIN, WORK, json, save

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

report=json.loads((HERE/'results.json').read_text())
panel=json.loads((WORK/'panel.json').read_text())
manifest={'config_sha256':sha(TRAIN/'config.json'),'native_optimizer_sha256':sha(TRAIN/'backend/graft.py'),
          'train_pool_sha256':sha(BASE/'train.parquet'),'panel_sha256':sha(WORK/'panel.json'),'steps':{}}
for step in (10,25):
    run=json.loads((HERE/f'step{step}.json').read_text())
    samples=json.loads((WORK/f'rollouts-{step}.json').read_text())
    assert all({k:r[k] for k in p}==p for r,p in zip(samples,panel,strict=True))
    assert all(hashlib.sha256(str(r['answer']).encode()).hexdigest()==a['answer_sha256'] for r,a in zip(samples,run['samples'],strict=True))
    records={r['qid']:r for r in run['samples']}
    seen=set()
    for i,f in enumerate(run['folds']):
        pre=json.loads((WORK/f'first-order-{step}-{i}.json').read_text())
        for k,v in pre.items():assert f[k]==v
        assert -1<=f['old_cos']<=1 and abs(f['normalized_T'])<=2
        q=f['rows']
        for x in q:
            assert x['qid'] not in seen and x['tokens']==records[x['qid']]['tokens']
            seen.add(x['qid'])
        scale=sum(x['tokens'] for x in q)
        diff=sum(x['M']-x['G'] for x in q)/scale
        assert math.isclose(diff,report[str(step)]['folds'][i]['delta'],rel_tol=1e-10)
    assert len(seen)==128
    ckpt=TRAIN/f'checkpoints/global_step_{step}/actor'
    manifest['steps'][step]={'rollouts_sha256':sha(WORK/f'rollouts-{step}.json'),'fixed_top16_sha256':sha(WORK/f'frozen-{step}.pt'),
        'export':json.loads((WORK/f'export/{step}/verified.json').read_text()),
        'fp32_shards':{f.name:sha(f) for key in ('model','optim') for f in sorted(ckpt.glob(f'{key}_world_size_4_rank_*.pt'))}}
save(HERE/'verification.json',manifest)

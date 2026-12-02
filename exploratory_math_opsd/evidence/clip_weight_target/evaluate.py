"""Preserve the historical four logical TP=1 shards, two sequential shards per physical GPU."""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

from train import HERE,ROOT,WORK,link,save,sha
from four_engines import merge
from math500_trajectory import DATA,DIGEST
from objective import ARMS


def settings(ds,arm):
    math = ds=='nonthinking'
    name=arm+'@100'
    folder=WORK/'evaluation'/ds/name
    alias=ROOT/'run/math500-long-seed1001-n2'/('nonthinking-'+name) if math else ROOT/'run/evaluation'/name/'aime24'
    alias.parent.mkdir(exist_ok=True,parents=True)
    link(alias,folder)
    adapter=ROOT/'run'/arm/'checkpoint-100'
    digest=sha(adapter/'adapter_model.safetensors')
    assert digest==json.loads((WORK/arm/'trained.json').read_text())['adapters']['100']
    if math:
        assert sha(DATA/'test.jsonl')==DIGEST
        table=pq.read_table(DATA/'test.parquet')
        assert table.to_pylist()==[json.loads(l) for l in (DATA/'test.jsonl').read_text().splitlines()]
    else:
        parquet,=(ROOT/'datasets/aime24/data').glob('*.parquet')
        table=pq.read_table(parquet)
    return table,folder,adapter,digest


def lane_run(ds,arm,lane,gpu):
    table,folder,adapter,digest=settings(ds,arm)
    math=ds=='nonthinking'
    shard=folder/f'lane{lane}.parquet'
    dest=folder/f'lane{lane}.json'
    proof=folder/f'lane{lane}.pending.adapter.json'
    if not dest.exists():
        pq.write_table(table.take(pa.array(list(range(lane,len(table),4)))),shard)
        cmd=[sys.executable,str(HERE.parents[1]/'verified_eval.py'),'--base_model',str(ROOT/'models/Qwen3-1.7B'),
             '--checkpoint_dir',str(adapter),'--dataset','math500' if math else 'aime24','--local_eval_file',str(shard),
             '--enable_thinking' if not math else '--no_thinking','--temperature','.7' if math else '1.0',
             '--top_p','.8' if math else '.95','--top_k','20' if math else '-1','--min_p','0','--presence_penalty','0',
             '--val_n','2' if math else '12','--seed','1001','--max_new_tokens','16384' if math else '38912',
             '--tensor_parallel_size','1','--output_file',str(dest.with_suffix('.pending'))]
        with (folder/f'lane{lane}.log').open('a') as f:
            subprocess.run(cmd,cwd=ROOT/'source',env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=f,stderr=subprocess.STDOUT,check=True)
        dest.with_suffix('.pending').replace(dest)
    p=json.loads(proof.read_text())
    assert p['adapter']==str(adapter) and p['sha256']==digest and p['resident_ids']


def main():
    def worker(gpu):
        for arm in ARMS:
            for ds in ('aime24','nonthinking'):
                for lane in (gpu,gpu+2):
                    lane_run(ds,arm,lane,gpu)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker,range(2)))
    for arm in ARMS:
        for ds in ('aime24','nonthinking'):
            table,folder,adapter,digest=settings(ds,arm)
            rows=[json.loads((folder/f'lane{i}.json').read_text()) for i in range(4)]
            col=next(k for k in ('problem','question','Problem') if k in table.column_names)
            math=ds=='nonthinking'
            merged=merge(rows,table[col].to_pylist(),questions=500 if math else 30,samples=2 if math else 12)
            config=dict(seed=1001,val_n=2 if math else 12,enable_thinking=not math,max_new_tokens=16384 if math else 38912,
                        adapter=str(adapter),temperature=.7 if math else 1.,top_p=.8 if math else .95,top_k=20 if math else -1,min_p=0.,presence_penalty=0.)
            assert all(merged[k]==v for k,v in config.items())
            assert sum(g['correct'] for r in merged['results'] for g in r['generations'])==merged['average_at_n']
            dest=folder/('answers.json' if math else '1001.json')
            save(dest,merged)
            save(folder/('receipt.json' if math else '1001.receipt.json'),dict(
                sha256=sha(dest),answers_sha256=sha(dest),adapter_sha256=digest,config=config,
                layout='4 logical TP1 shards on 2 physical GPUs',evaluator_sha256=sha(ROOT/'source/eval/evaluate_math.py')))
if __name__=='__main__':main()

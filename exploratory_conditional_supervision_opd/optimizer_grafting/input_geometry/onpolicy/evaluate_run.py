"""Use the existing long-context task scorer, four logical shards on two GPUs."""
import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/data5/ForkAudit/head-full-gram/formal')
sys.path.insert(0,str(HERE.parents[1]/'gen2_training'))
import evaluate as previous
previous.ROOT=ROOT.parent
hist=previous.hist


def evaluate_lane(task, lane):
    if hist.verified(ROOT,'formal',task,lane):
        return
    with (ROOT/f'eval-{task}-{lane}.log').open('a') as log:
        subprocess.run([hist.EP,__file__,task,str(lane)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(lane%2),
                       HF_HUB_OFFLINE='1',TMPDIR=str(ROOT/'tmp'),XDG_CACHE_HOME=str(ROOT/'cache')),
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    assert hist.verified(ROOT,'formal',task,lane)


def main():
    while not (ROOT/'completed.json').exists():
        time.sleep(30)
    previous.export_model('formal')
    results={}
    for task in ('aime24','aime25','math500'):
        with ThreadPoolExecutor(2) as pool:
            for start in (0,2):
                list(pool.map(lambda i:evaluate_lane(task,i),range(start,start+2)))
        scores={}
        for lane in range(4):
            with gzip.open(ROOT/f'evaluation/formal/{task}/{lane}.jsonl.gz','rt') as f:
                for line in f:
                    row=json.loads(line)
                    key=(row['question'],row['sample'])
                    assert key not in scores
                    scores[key]=int(row['correct'])
        n,k=(500,2) if task=='math500' else (30,12)
        assert len(scores)==n*k
        rates=np.array([sum(scores[q,j] for j in range(k))/k for q in range(n)])
        results[task]=dict(accuracy=rates.mean(),per_question=rates.tolist())
        (ROOT/'task_results.json').write_text(json.dumps(results,indent=2))
    (ROOT/'eval_complete.json').write_text(json.dumps({k:v['accuracy'] for k,v in results.items()}))


if __name__=='__main__':
    if len(sys.argv)>1:previous.shard('formal',sys.argv[1],int(sys.argv[2]))
    else:main()

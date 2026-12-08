"""Run on one GPU retired by the existing context-margin evaluation lane."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from assets import HERE, STORE

PRIOR = Path('/mnt/data4/ForkAudit/context-margin-50')


def retired(gpu, status):
    if status.startswith('paused after verified Mean 50') and (PRIOR/'STOP_AFTER_MEAN').exists():
        receipt=PRIOR/'cm-Mean-formal/verified.json'
        return receipt.exists() and json.loads(receipt.read_text())=={'arm':'Mean','steps':50}
    if status.startswith('complete:'):
        return True
    if status != 'long benchmark shards':
        return False
    for arm in ('Mean','Difference'):
        for task in ('math500','aime24','aime25'):
            receipt=PRIOR/'evaluation'/arm/task/f'{gpu}.jsonl.receipt.json'
            if not receipt.is_file():
                return False
            try:
                rows=json.loads(receipt.read_text())['rows']
            except (OSError,ValueError,KeyError):
                return False
            expected=len(range(gpu,500 if task=='math500' else 30,4))*(2 if task=='math500' else 12)
            if rows!=expected:
                return False
    return True


def idle():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                                 '--format=csv,noheader,nounits'],text=True)
    status=(PRIOR/'status').read_text().strip()
    return {gpu for gpu,mb,util in (map(int,line.split(',')) for line in raw.splitlines())
            if mb<500 and util<5 and retired(gpu,status)}


def announce(text):
    tmp=STORE/'status.tmp'
    tmp.write_text(text+'\n');tmp.replace(STORE/'status')
    print(text,flush=True)


def main():
    STORE.mkdir(exist_ok=True,parents=True)
    with (STORE/'run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        announce('waiting for a GPU released by the context-margin experiment')
        previous=set()
        while True:
            current=idle()
            if current & previous:
                cards=sorted(current & previous)[:2]
                break
            previous=current
            time.sleep(5)
        def run(card,name,*args):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(card),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                     TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
            print(f'GPU {card}: {name} '+ ' '.join(args),flush=True)
            with (STORE/('-'.join([name,*args])+'.log')).open('a') as log:
                subprocess.run([sys.executable,'-u',HERE/name,*args],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        def lane(index):
            card=cards[index]
            for arm in ('Direct-1','Functional-1')[index::len(cards)]:
                if not (HERE/(arm+'.json')).is_file():
                    run(card,'train.py',arm)
                if not (STORE/arm/'graded.json').exists():
                    run(card,'evaluate.py',arm)
                control='Base' if arm=='Direct-1' else 'Phi'
                if not (STORE/control/'graded.json').exists():
                    run(card,'evaluate.py',control)
        announce('active on released GPUs '+','.join(map(str,cards)))
        with ThreadPoolExecutor(len(cards)) as pool:
            list(pool.map(lane,range(len(cards))))
        run(cards[0],'report.py')
        announce('complete: both training arms, matched evaluation and four-model generation verified')


if __name__=='__main__':
    main()

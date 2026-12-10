"""Evaluate verified first-generation snapshots only after preceding GPU jobs finish."""
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue, Empty

HERE=Path(__file__).resolve().parent
OPT=HERE.parents[1]
ROOT=Path('/mnt/data5/ForkAudit/first-generation-aime')
FORMAL=Path('/mnt/data4/ForkAudit/graft-A')
sys.path.insert(0,str(OPT/'gen2_training'))
import evaluate as previous
previous.ROOT=ROOT


def prepare(arm):
    import torch
    from safetensors.torch import save_file
    from safetensors import safe_open
    sys.path.insert(0,str(OPT/'block_transfer'))
    from snapshot import snapshots
    run=ROOT/arm
    export=run/'export'
    export.mkdir(parents=True,exist_ok=True)
    for name in ('cache','tmp'):(run/name).mkdir(exist_ok=True)
    if not (run/'student').exists():(run/'student').symlink_to(FORMAL/'student')
    out=export/'model.safetensors'
    stamp=run/'verified.json'
    if stamp.exists():
        assert previous.hist.sha(out)==json.loads(stamp.read_text())['sha256']
        return
    src=snapshots(int(arm),'cpu')[0]
    for f in (FORMAL/'export').iterdir():
        if f.is_file() and f.suffix in ('.json','.jinja') and f.name!='verified.json':
            shutil.copy2(f,export/f.name)
    ref=FORMAL/'export/model.safetensors'
    with safe_open(str(ref),framework='pt') as f:
        assert set(src.shapes)==set(f.keys())
        assert all(f.get_slice(n).get_dtype()=='BF16' for n in f.keys())
    vals={n:src.get_parameter(n).bfloat16() for n in src.shapes}
    tmp=out.with_suffix('.partial')
    save_file(vals,str(tmp),metadata={'format':'pt'})
    del vals
    with safe_open(str(tmp),framework='pt') as f:
        for n in src.shapes:
            assert torch.equal(f.get_tensor(n),src.get_parameter(n).bfloat16())
    tmp.replace(out)
    stamp.write_text(json.dumps(dict(step=int(arm),field='graft',sha256=previous.hist.sha(out))))


def idle(gpu):
    used=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used',
                                 '--format=csv,noheader,nounits'],text=True)
    return int(used.strip())<1200


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    deps=[OPT/'power_precondition'/f'step{s}.json' for s in (1,25)]+[
        ROOT.parent/a/'formal/task_results.json' for a in ('row-graft','cap3')]
    while not all(p.is_file() for p in deps) or not any(idle(gpu) for gpu in (0,1)):
        time.sleep(30)
    results={}
    for arm in ('10','25'):
        run=ROOT/arm
        prepare(arm)
        jobs=Queue()
        for task in ('aime24','aime25'):
            for lane in (3,0,1,2):
                if not previous.hist.verified(run,arm,task,lane):jobs.put((task,lane))
        def worker(gpu):
            while not jobs.empty():
                if not idle(gpu):
                    time.sleep(15)
                    continue
                try:task,lane=jobs.get_nowait()
                except Empty:return
                for attempt in range(3):
                    while not idle(gpu):time.sleep(15)
                    with (run/f'{task}-{lane}.log').open('a') as log:
                        subprocess.run([previous.hist.EP,__file__,arm,task,str(lane)],stdout=log,stderr=subprocess.STDOUT,
                            env=dict(os.environ,HF_HUB_OFFLINE='1',CUDA_VISIBLE_DEVICES=str(gpu),TMPDIR=str(run/'tmp'),
                                     XDG_CACHE_HOME=str(run/'cache'),OPENBLAS_NUM_THREADS='1'))
                    if previous.hist.verified(run,arm,task,lane):break
                else:raise RuntimeError((arm,task,lane))
        with ThreadPoolExecutor(2) as pool:list(pool.map(worker,(0,1)))
        scores={}
        for task in ('aime24','aime25'):
            responses={}
            for i in range(4):
                assert previous.hist.verified(run,arm,task,i)
                path=run/f'evaluation/{arm}/{task}/{i}.jsonl.gz'
                receipt=json.loads(path.with_suffix('.receipt.json').read_text())
                assert receipt['weight_files']['model.safetensors']==json.loads((run/'verified.json').read_text())['sha256']
                with gzip.open(path,'rt') as records:
                    for r in map(json.loads,records):
                        key=r['question'],r['sample']
                        assert key not in responses and key[0]%4==i and r['seed']==1001+key[0]
                        responses[key]=int(r['correct'])
            counts=[sum(responses[q,j] for j in range(12)) for q in range(30)]
            assert len(responses)==360
            scores[task]=dict(correct=sum(counts),total=360,per_question=counts)
        scores['aime_macro']=(scores['aime24']['correct']+scores['aime25']['correct'])/720
        results[arm]=scores
        (run/'task_results.json').write_text(json.dumps(scores,indent=2)+'\n')
    (ROOT/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)>1:previous.shard(sys.argv[1],sys.argv[2],int(sys.argv[3]))
    else:main()

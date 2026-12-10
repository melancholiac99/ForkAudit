"""Launch the paired-budget head intervention and the archived AIME scorer."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'onpolicy'))
import train as parent
import evaluate_run as evaluation

BASELINE = parent.ROOT
ARM = os.environ.get('HEAD_TRAINING_ARM','row-graft')
if ARM not in ('row-graft','cap3'):
    raise ValueError(ARM)
ROOT = Path('/mnt/data5/ForkAudit')/ARM/'formal'
CHECKPOINTS = Path('/root')/(ARM+'-data')/'checkpoints'
SHORT = Path('/tmp')/(ARM+'-a')


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    for path, target in [(ROOT/'checkpoints', CHECKPOINTS), (SHORT, ROOT)]:
        if not path.exists():
            path.symlink_to(target)
        assert path.resolve() == target
    backend = ROOT/'backend'
    shutil.copytree(BASELINE/'backend', backend, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__'))
    update = backend/'head_update.py'
    if ARM=='cap3':
        parent.edit(update,'ridge=c.diag().mean()', '''spectrum=torch.linalg.eigvalsh(c)
            ridge=torch.maximum(c.diag().mean(),(spectrum[-1]-3*spectrum[0].clamp_min(0))/2)
            assert ((spectrum[-1]+ridge)/(spectrum[0]+ridge)).item() <= 3.000001''')
    else:
        parent.edit(update, 'proposal=((calibration@inverse)@moment.T)*scale',
                    '''from budgets import row_direction
        revised=row_direction(moment,moment@inverse)
        proposal=(calibration@revised.T)*scale''')
        parent.edit(update, '        revised=moment@inverse\n', '')
        shutil.copy(HERE.parent/'budgets.py', backend)
    source = update.read_text()
    start = source.index('    path = directory/f\'{dist.get_rank()}.pt\'')
    end = source.index('    graft.MARKS=set()', start)
    update.write_text(source[:start]+source[end:])
    trainer = backend/'verl/trainer/ppo/ray_trainer.py'
    parent.edit(trainer,'self.global_steps in (5,10,25,50)','self.global_steps == 50')
    parent.edit(trainer,'                if self.global_steps in (10,25):\n                    progress_bar.close()\n                    return\n','')
    argv = [s.replace(str(BASELINE),str(ROOT)).replace('/tmp/fullgram-a',str(SHORT))
            for s in json.loads((BASELINE/'argv.json').read_text())]
    key = 'actor_rollout_ref.actor.checkpoint.save_contents='
    idx, = [i for i,s in enumerate(argv) if s.startswith(key)]
    argv[idx] = key+'[model]'
    for path in ('tmp','hf','cache'):
        (ROOT/path).mkdir(exist_ok=True)
    (ROOT/'argv.json').write_text(json.dumps(argv,indent=2))
    return argv


def main():
    if not (ROOT/'completed.json').exists():
        argv = prepare()
        env = dict(os.environ,GRAFT_RUN=str(ROOT),CUDA_VISIBLE_DEVICES='0,1',HF_HUB_OFFLINE='1',
                   WANDB_MODE='disabled',PYTHONPATH=str(ROOT/'backend')+':'+str(Path(argv[1]).parent),
                   VERL_FILE_LOGGER_PATH=str(ROOT/'driver.jsonl'),TMPDIR=str(ROOT/'tmp'),
                   XDG_CACHE_HOME=str(ROOT/'cache'),HF_HOME=str(ROOT/'hf'),OPD_MIN_FREE_GB='0.25')
        with (ROOT/'launch.log').open('a') as log:
            subprocess.run(argv,env=env,cwd=Path(argv[1]).parents[2],stdout=log,stderr=subprocess.STDOUT,check=True)
        receipts = list(map(json.loads,(ROOT/'geometry.jsonl').read_text().splitlines()))
        assert [r['step'] for r in receipts] == list(range(1,51))
        assert all(abs(r['actual_kl']-r['target_kl'])<=max(1e-13,1.01e-5*r['target_kl']) for r in receipts)
        assert int((CHECKPOINTS/'latest_checkpointed_iteration.txt').read_text())==50
        for rank in (0,1):
            assert (CHECKPOINTS/f'global_step_50/actor/model_world_size_2_rank_{rank}.pt').stat().st_size>0
        (ROOT/'completed.json').write_text('{"steps":50}\n')
    evaluation.ROOT=ROOT
    evaluation.previous.ROOT=ROOT.parent
    evaluation.previous.export_model('formal')
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue, Empty
    jobs=Queue()
    # Long prior shards start early. A free GPU immediately takes the next logical shard.
    for task,i in [('aime24',3),('aime25',2),('aime25',0),('aime24',0),('aime24',1),
                   ('aime25',3),('aime25',1),('aime24',2)]:
        if not evaluation.hist.verified(ROOT,'formal',task,i):
            jobs.put((task,i))
    def worker(gpu):
        while True:
            try:
                task,i=jobs.get_nowait()
            except Empty:
                return
            with (ROOT/f'eval-{task}-{i}.log').open('a') as log:
                subprocess.run([evaluation.hist.EP,__file__,task,str(i)],env=dict(os.environ,
                    CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TMPDIR=str(ROOT/'tmp'),
                    XDG_CACHE_HOME=str(ROOT/'cache')),stdout=log,stderr=subprocess.STDOUT,check=True)
            assert evaluation.hist.verified(ROOT,'formal',task,i)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(worker,range(2)))
    import gzip
    scores={}
    for task in ('aime24','aime25'):
        rows={}
        for i in range(4):
            with gzip.open(ROOT/f'evaluation/formal/{task}/{i}.jsonl.gz','rt') as f:
                for r in map(json.loads,f):
                    key=(r['question'],r['sample'])
                    assert key not in rows and key[0]%4==i
                    rows[key]=int(r['correct'])
        counts=[sum(rows[q,j] for j in range(12)) for q in range(30)]
        assert len(rows)==360
        scores[task]=dict(correct=sum(counts),total=360,per_question=counts)
    scores['aime_macro']=sum(scores[t]['correct'] for t in ('aime24','aime25'))/720
    (ROOT/'task_results.json').write_text(json.dumps(scores,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        evaluation.previous.ROOT=ROOT.parent
        evaluation.previous.shard('formal',sys.argv[1],int(sys.argv[2]))
    else:
        main()

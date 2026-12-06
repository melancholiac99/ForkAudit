"""Run eligible interventions and compare them with paired historical trajectories."""
import gzip
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from diagnostics_report import gate

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run_sequence as history

ROOT=history.BASE.parent/'conditional-mechanism'
ROOT.mkdir(exist_ok=True)
VP=history.VP
TASKS=history.TASKS


def score(arm,task):
    if arm in ('A','B0'):
        root=history.SHORT
        state='short50' if arm=='A' else arm
    elif arm in ('B','C','D'):
        root=history.ROOT
        state=arm
    else:
        root=ROOT
        state=arm
    count,k=(500,2) if task=='math500' else (30,12)
    correct=np.full((count,k),np.nan)
    lengths=correct.copy()
    for lane in range(4):
        assert history.verified(root,state,task,lane)
        with gzip.open(root/'evaluation'/state/task/f'{lane}.jsonl.gz','rt') as f:
            for line in f:
                r=json.loads(line); idx=(r['question'],r['sample'])
                assert np.isnan(correct[idx])
                correct[idx]=r['correct'];lengths[idx]=r['length']
    assert np.isfinite(correct).all()
    return correct.mean(1),float(lengths.mean())


def compare(arm):
    rng=np.random.default_rng(20261124)
    result={};macro=[]
    for task in TASKS:
        vals={a:score(a,task) for a in ('A','B0','C',arm)}
        z,a,c,new=[vals[key][0] for key in ('B0','A','C',arm)]
        idx=rng.integers(len(z),size=(10000,len(z)))
        paired=new-c
        boot=paired[idx].mean(1)
        result[task]=dict(accuracy=new.mean(),length=vals[arm][1],delta_C_pp=100*paired.mean(),ci=np.percentile(boot*100,[2.5,97.5]).tolist(),retention=(new-z).mean()/(a-z).mean())
        if task!='math500':macro.append((boot,[new.mean(),paired.mean(),(new-z).mean(),(a-z).mean()]))
    acc,dif,gain,ref=np.mean([m[1] for m in macro],axis=0)
    result['macro']=dict(accuracy=acc,delta_C_pp=100*dif,ci=np.percentile(100*np.mean([m[0] for m in macro],axis=0),[2.5,97.5]).tolist(),retention=gain/ref)
    (HERE/f'{arm}_results.json').write_text(json.dumps(result,indent=2)+'\n')
    report=HERE/('H2_REPORT.md' if arm in ('E','Entropy') else ('H3_REPORT.md' if arm=='F' else 'H4_REPORT.md'))
    marker=f'\n## {arm} 训练与评测'
    txt=report.read_text().split(marker)[0]+marker+'\n\n| 数据 | 准确率 | 平均长度 | 相对 C 百分点 [95% CI] | 相对原版 A 的收益保留 |\n|---|---:|---:|---|---:|\n'
    for t,r in result.items():
        lo,hi=r['ci']
        txt+=f"| {t} | {r['accuracy']:.2%} | {round(r['length']) if 'length' in r else '—'} | {r['delta_C_pp']:+.2f} [{lo:.2f}, {hi:.2f}] | {r['retention']:.1%} |\n"
    report.write_text(txt)
    return result


def shard(arm,task,lane):
    sys.path.insert(0,str(HERE.parents[1]/'exploratory_selfrl_opd'))
    import benchmark
    benchmark.ROOT=ROOT
    benchmark.model_path=lambda _:ROOT/arm/'formal/export50'
    benchmark.shard(arm,task,lane)


def run_arm(arm):
    for smoke in (True,False):
        stage=ROOT/arm/('smoke' if smoke else 'formal')
        if not (stage/'verified.json').exists():
            subprocess.run([VP,HERE/'train.py',arm,'--execute']+(['--smoke'] if smoke else []),check=True)
        dest=HERE/'logs'/arm/stage.name
        dest.mkdir(parents=True,exist_ok=True)
        for name in ('verified.json','feedback.jsonl','argv.json','training_log.jsonl','sources.json'):
            shutil.copy2(stage/name,dest/name)
    stage=ROOT/arm/'formal'
    if not (stage/'export.json').exists():
        dst=stage/'export50'
        subprocess.run([VP,'-m','verl.model_merger','merge','--backend','fsdp','--local_dir',stage/'checkpoints/global_step_50/actor','--target_dir',dst],env=dict(os.environ,PYTHONPATH=str(stage/'backend'),HF_HUB_OFFLINE='1'),check=True)
        weights=list(dst.glob('*.safetensors'))
        assert weights
        (stage/'export.json').write_text(json.dumps({p.name:history.sha(p) for p in weights}))
    if not (ROOT/'student').exists():(ROOT/'student').symlink_to(history.BASE/'student')
    def lane_run(lane):
        for task in TASKS:
            if history.verified(ROOT,arm,task,lane): continue
            with (ROOT/f'eval-{arm}-{task}-{lane}.log').open('a') as log:
                p=subprocess.Popen([history.EP,__file__,arm,task,str(lane)],stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(lane),HF_HUB_OFFLINE='1',TMPDIR=str(history.BASE/'tmp'),XDG_CACHE_HOME=str(history.BASE/'cache')))
                while p.poll() is None:
                    try:p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        if history.verified(ROOT,arm,task,lane):
                            p.terminate()
                assert history.verified(ROOT,arm,task,lane),(arm,task,lane,p.returncode)
    with ThreadPoolExecutor(4) as workers:list(workers.map(lane_run,range(4)))
    return compare(arm)


if __name__=='__main__':
    if len(sys.argv)>1:
        shard(sys.argv[1],sys.argv[2],int(sys.argv[3]))
    else:
        e=run_arm('E')
        if e['macro']['ci'][1]<0:run_arm('Entropy')
        if gate():run_arm('F')
        run_arm('G')
        (ROOT/'completion.json').write_text(json.dumps({p.stem:json.loads(p.read_text()) for p in sorted(HERE.glob('*_results.json'))},indent=2))

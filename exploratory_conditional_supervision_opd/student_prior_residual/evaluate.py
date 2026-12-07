"""Evaluate both 50-step models and pair all comparisons by historical question ID."""
import gzip
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_sequence as hist

ROOT = hist.BASE.parent/'student-prior-residual'
ARMS = ('I-Anchor','Residual')


def evaluate(arm):
    r = ROOT/arm/'formal'
    assert (r/'verified.json').is_file()
    out = r/'export50'
    if not (r/'export.json').exists():
        subprocess.run([hist.VP,'-m','verl.model_merger','merge','--backend','fsdp','--local_dir',
                        r/'checkpoints/global_step_50/actor','--target_dir',out],check=True,
                       env=dict(os.environ,PYTHONPATH=str(r/'backend'),HF_HUB_OFFLINE='1'))
        weights = list(out.glob('*.safetensors'))
        assert weights
        (r/'export.json').write_text(json.dumps({p.name:hist.sha(p) for p in weights}))
    link = ROOT/'student'
    if not link.exists():
        link.symlink_to(hist.BASE/'student')

    def lane_run(lane):
        for task in hist.TASKS:
            if hist.verified(ROOT,arm,task,lane):
                continue
            with (ROOT/f'eval-{arm}-{task}-{lane}.log').open('a') as log:
                proc = subprocess.Popen([hist.EP,__file__,arm,task,str(lane)],stdout=log,stderr=subprocess.STDOUT,
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(lane),HF_HUB_OFFLINE='1',
                                 TMPDIR=str(hist.BASE/'tmp'),XDG_CACHE_HOME=str(hist.BASE/'cache')))
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        if hist.verified(ROOT,arm,task,lane):
                            proc.terminate()
                assert hist.verified(ROOT,arm,task,lane),(arm,task,lane,proc.returncode)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lane_run,range(4)))


def report():
    import numpy as np
    refs = {'Base':(hist.SHORT,'B0'),'A':(hist.SHORT,'short50'),'C':(hist.ROOT,'C'),
            'G':(hist.BASE.parent/'conditional-mechanism','G'),'D':(hist.ROOT,'D')}
    refs.update({a:(ROOT,a) for a in ARMS})
    rng = np.random.default_rng(20261124)
    result = {}
    per_question = {}
    distributions = {}
    for task in hist.TASKS:
        n,k = (500,2) if task == 'math500' else (30,12)
        draw = rng.integers(n,size=(10000,n))
        result[task] = {}
        per_question[task] = {}
        distributions[task] = {}
        for label,(root,state) in refs.items():
            scores = np.full((n,k),np.nan)
            lengths,missing = [],[]
            for lane in range(4):
                assert hist.verified(root,state,task,lane)
                with gzip.open(root/'evaluation'/state/task/f'{lane}.jsonl.gz','rt') as f:
                    for line in f:
                        row = json.loads(line)
                        index = (row['question'],row['sample'])
                        assert np.isnan(scores[index])
                        scores[index] = row['correct']
                        lengths.append(row['length'])
                        missing.append(not row['answer'])
            assert np.isfinite(scores).all()
            by_q = scores.mean(axis=1)
            per_question[task][label] = by_q.tolist()
            result[task][label] = dict(accuracy=float(scores.mean()),mean_tokens=float(np.mean(lengths)),
                                       missing_rate=float(np.mean(missing)))
            distributions[task][label] = by_q[draw].mean(axis=1)
    result['AIME Macro'] = {}
    distributions['AIME Macro'] = {}
    for label in refs:
        result['AIME Macro'][label] = {'accuracy':float(np.mean([result[t][label]['accuracy'] for t in ('aime24','aime25')]))}
        distributions['AIME Macro'][label] = (distributions['aime24'][label]+distributions['aime25'][label])/2
    for task,rows in result.items():
        for arm in ARMS:
            for ref in ('Base','A','C','G','D','I-Anchor'):
                if ref == arm: continue
                boot = distributions[task][arm]-distributions[task][ref]
                rows[arm].setdefault('paired_pp',{})[ref] = [100*(rows[arm]['accuracy']-rows[ref]['accuracy']),*np.percentile(100*boot,[2.5,97.5]).tolist()]
    (HERE/'per_question.json').write_text(json.dumps(per_question))
    (HERE/'training_results.json').write_text(json.dumps(result,indent=2))
    for arm in ARMS:
        logs = HERE/'logs'/arm
        logs.mkdir(parents=True,exist_ok=True)
        for n in ('argv.json','training_log.jsonl','feedback.jsonl','verified.json','export.json'):
            shutil.copy2(ROOT/arm/'formal'/n, logs/n)
    lines = ['','## 研究者指定的 50 步训练复核','','|组别|AIME24|AIME25|AIME Macro|MATH500|','|---|---:|---:|---:|---:|']
    for label in refs:
        lines.append('|'+label+'|'+'|'.join(f"{result[t][label]['accuracy']:.2%}" for t in ('aime24','aime25','AIME Macro','math500'))+'|')
    for task in ('AIME Macro','math500'):
        delta,low,high = result[task]['Residual']['paired_pp']['I-Anchor']
        lines+=['',f'{task} 上 Residual 减 I-Anchor 为 {delta:+.2f} 个百分点，题级配对 95% 区间 [{low:+.2f}, {high:+.2f}]。区间仅反映题目重采样。']
    report_path = HERE/'REPORT.md'
    report_path.write_text(report_path.read_text().split('\n## 研究者指定的 50 步训练复核')[0]+'\n'.join(lines)+'\n')


if __name__ == '__main__':
    if len(sys.argv) == 4:
        sys.path.insert(0,str(HERE.parents[1]/'exploratory_selfrl_opd'))
        import benchmark
        benchmark.ROOT = ROOT
        benchmark.model_path = lambda _:ROOT/sys.argv[1]/'formal/export50'
        benchmark.shard(sys.argv[1],sys.argv[2],int(sys.argv[3]))
    else:
        for arm in ARMS:
            evaluate(arm)
        report()

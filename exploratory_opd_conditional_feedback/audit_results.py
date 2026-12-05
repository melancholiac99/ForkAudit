"""CPU-only archive verification against raw generations, feedback and training logs."""
import gzip
import hashlib
import json
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = Path('/run/selfrl').resolve()
ROOT = BASE.parent/'conditional-feedback'
SHORT = BASE.parent/'short-prefix-opd'
TASKS = ('math500','aime24','aime25')
MODELS = {'B0':(SHORT,'B0'), 'A':(SHORT,'short50'), 'B':(ROOT,'B'), 'C':(ROOT,'C')}


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(8<<20),b''):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(name,value):
    (HERE/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def lines(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def training():
    result={}
    for arm in 'ABC':
        run=SHORT/'baseline-2048' if arm=='A' else ROOT/arm/'formal'
        log=lines(run/'training_log.jsonl')
        assert [r['step'] for r in log]==list(range(1,51))
        data=[r['data'] for r in log]
        def total(key):
            return sum(r[key] for r in data)
        steps=total('timing_s/step')
        if arm=='A':
            wall=read(run/'receipt.json')['wall_seconds']
        else:
            assert read(run/'verified.json')['step']==50
            start=float(subprocess.check_output(['stat','-c','%W',str(run/'launch.log')]))
            wall=(run/'verified.json').stat().st_mtime-start
        stats=dict(rows=50,generated_tokens=total('selfrl/response_tokens'),step_seconds=steps,
                   wall_seconds=wall,allocated_gpu_hours=4*wall/3600,
                   teacher_scoring_seconds=total('timing_s/compute_rm_score'),
                   rollout_seconds=total('timing_s/gen'),student_logprob_seconds=total('timing_s/compute_log_prob'),
                   actor_seconds=total('timing_s/update_actor'),natural_fraction=total('selfrl/natural_eos')/50,
                   peak_bytes=max(r['selfrl/peak_allocated_bytes'] for r in data))
        stats['supervised_tokens']=stats['generated_tokens']
        if arm!='A':
            src=lines(run/'feedback.jsonl')
            assert [(r['step'],r['positions']) for r in src]==[(r['step'],r['data']['selfrl/response_tokens']) for r in log]
            def avg(key):
                return float(np.average([r[key] for r in src],weights=[r['positions'] for r in src]))
            stats.update(M=avg('M'),same_state_M=avg('original_M'),fallback=avg('fallback'),
                         feature_distance=avg('feature_distance_mean'),top16_mass=avg('top16_mass'),
                         donor_unique_fraction=sum(r['distinct_donors'] for r in src)/stats['supervised_tokens'])
            stats['rms_ratio']=(stats['M']/stats['same_state_M'])**0.5
            dest=HERE/'training'/arm
            dest.mkdir(parents=True,exist_ok=True)
            for name in ('argv.json','sources.json','verified.json','export.json'):
                shutil.copyfile(run/name,dest/name)
            shutil.copyfile(ROOT/arm/'smoke/verified.json',dest/'smoke.json')
            for name in ('feedback.jsonl','training_log.jsonl'):
                (dest/(name+'.gz')).write_bytes(gzip.compress((run/name).read_bytes(),mtime=0))
        result[arm]=stats
    return result


def evaluate():
    final=read(ROOT/'final.json')
    rng=np.random.default_rng(20261124)
    paired_macro={}
    question_scores={}
    manifest={}
    extras={}
    grader_sha=sha(Path('/mnt/data/ForkAudit/math-opsd/source/eval/evaluate_math.py'))
    weights={arm:{p.name:sha(p) for p in folder.glob('*.safetensors')} for arm,folder in
             [('A',SHORT/'export50'),('B0',BASE/'student'),('B',ROOT/'B/formal/export50'),('C',ROOT/'C/formal/export50')]}
    for task in TASKS:
        n,k=(500,2) if task=='math500' else (30,12)
        draws=rng.integers(n,size=(10000,n))
        by_arm={}
        for arm,(root,state) in MODELS.items():
            scores=np.full((n,k),-1,dtype=int)
            lengths=[]; repeats=[]; natural=missing=capped=0; budgets={}; lane_seconds=[]
            for lane in range(4):
                path=root/'evaluation'/state/task/f'{lane}.jsonl.gz'
                receipt=path.with_suffix('.receipt.json')
                info=read(receipt)
                assert info['sha256']==sha(path) and info['weight_files']==weights[arm] and info['grader_sha256']==grader_sha
                manifest[str(path)]=info
                if arm in ('B','C'):
                    logfile=root/f'eval-{state}-{task}-{lane}.log'
                    start=re.search(r'INFO (\d\d-\d\d \d\d:\d\d:\d\d)',logfile.read_text()).group(1)
                    end=datetime.fromtimestamp(receipt.stat().st_mtime)
                    lane_seconds.append((end-datetime.strptime(f'{end.year}-{start}','%Y-%m-%d %H:%M:%S')).total_seconds())
                with gzip.open(path,'rt') as f:
                    count=0
                    for line in f:
                        r=json.loads(line);i,j=r['question'],r['sample']
                        assert i%4==lane and scores[i,j]==-1 and r['seed']==1001+i
                        scores[i,j]=int(r['correct']); ids=r['ids'];assert len(ids)==r['length']
                        lengths.append(len(ids)); natural+=r['finish']=='stop'; capped+=r['finish']=='length'; missing+=not r['answer']
                        for b,val in r['budget_accuracy'].items():
                            budgets[b]=budgets.get(b,0)+int(val)
                        windows=max(0,len(ids)-7)
                        repeats.append((windows-len(set(zip(*(ids[a:] for a in range(8))))))/windows if windows else 0.)
                        count+=1
                    assert count==info['rows']==len(range(lane,n,4))*k
            assert (scores>=0).all()
            by_arm[arm]=scores.mean(1)
            question_scores[f'{task}/{arm}']=scores.sum(1).tolist()
            model=final[task]['models'][arm]; size=scores.size
            for key,val in dict(accuracy=scores.mean(),mean_tokens=np.mean(lengths),natural=natural/size,
                                cap=capped/size,missing=missing/size).items():
                np.testing.assert_allclose(model[key],val)
            for b,val in budgets.items():
                np.testing.assert_allclose(model['budgets'][b],val/size)
            extras[f'{task}/{arm}']=dict(total_tokens=sum(lengths),repeat_8gram_fraction=float(np.mean(repeats)),
                                        eval_lane_hours=sum(lane_seconds)/3600 if lane_seconds else None)
        for key,stored in final[task]['paired'].items():
            a,b=key.split('-')
            d=100*(by_arm[a]-by_arm[b]); boot=d[draws].mean(1)
            np.testing.assert_allclose(d.mean(),stored['pp'])
            np.testing.assert_allclose(np.percentile(boot,[2.5,97.5]),stored['ci'],atol=1e-8)
            if task!='math500':
                paired_macro.setdefault(key,[]).append(boot)
    for key,arr in paired_macro.items():
        np.testing.assert_allclose(final['two_aime_macro'][key]['ci'],np.percentile(np.mean(arr,axis=0),[2.5,97.5]),atol=1e-8)
        np.testing.assert_allclose(final['two_aime_macro'][key]['pp'],np.mean([final[t]['paired'][key]['pp'] for t in ('aime24','aime25')]))
    save('shards.json',manifest);save('per_question_correct.json',question_scores);save('evaluation_cost.json',extras)
    save('final.json',final)


if __name__=='__main__':
    for filename,expected in read(HERE/'frozen_results.json')['inputs'].items():
        assert sha(ROOT/filename)==expected
    save('training_cost.json',training())
    evaluate()

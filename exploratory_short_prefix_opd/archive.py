"""Verify the retained short-prefix run and write its lightweight archive."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

root = Path('/run/selfrl').resolve().parent/'short-prefix-opd'
out = Path(__file__).resolve().parent
tasks = ('aime24','math500','aime25')
states = ('B0','short50')


def read(path):
    return json.loads(path.read_text())


def write(name, obj):
    (out/name).write_text(json.dumps(obj, indent=2)+'\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8<<20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    report = read(root/'final.json')
    runs = {}
    for name in ('profile-1024','profile-2048','baseline-2048'):
        rec = read(root/name/'receipt.json')
        rows = list(map(json.loads,(root/name/'training_log.jsonl').read_text().splitlines()))
        assert [r['step'] for r in rows] == list(range(1,rec['steps']+1))
        for key,val in rec['warm_mean'].items():
            np.testing.assert_allclose(val,np.mean([r['data'][key] for r in rows[1:]]))
        dest = out/'training'/name
        dest.mkdir(parents=True,exist_ok=True)
        for f in ('receipt.json','argv.json','training_log.jsonl'):
            shutil.copyfile(root/name/f,dest/f)
        runs[name] = rec
    merge = read(root/'merge_receipt.json')
    assert all(sha(Path(p)) == v for p,v in merge.items())
    checkpoints = {}
    for step in (25,50):
        ckpt = root/f'baseline-2048/checkpoints/global_step_{step}'
        weights = sorted((ckpt/'actor').glob('model_world_size_4_rank_*.pt'))
        assert len(weights) == 4
        checkpoints[str(step)] = {str(p):merge.get(str(p)) or sha(p) for p in weights}
    write('checkpoint_manifest.json', dict(model_shards=checkpoints,merge=merge))
    index = {}
    per_question = {}
    draws = []
    rng=np.random.default_rng(20261124)
    for task in tasks:
        n,k = (500,2) if task=='math500' else (30,12)
        scores = []
        for state in states:
            data = []
            for lane in range(4):
                f = root/'evaluation'/state/task/f'{lane}.jsonl.gz'
                rec = read(f.with_suffix('.receipt.json'))
                assert sha(f)==rec['sha256']
                assert rec['model']==str(root/'export50' if state=='short50' else root.parent/'selfrl-opd/student')
                expected_weights = weight_hashes[state]
                assert rec['weight_files']==expected_weights
                assert rec['grader_sha256']==grader_sha
                with gzip.open(f,'rt') as stream:
                    shard = [json.loads(line) for line in stream]
                assert len(shard)==rec['rows']
                assert all(r['question']%4==lane and r['seed']==1001+r['question'] and len(r['ids'])==r['length'] for r in shard)
                data.extend(shard)
                index[str(f)]=rec
            data.sort(key=lambda r:(r['question'],r['sample']))
            assert [(r['question'],r['sample']) for r in data]==[(i,j) for i in range(n) for j in range(k)]
            y=np.array([r['correct'] for r in data]).reshape(n,k)
            stats=report[task]['states'][state]
            for key,val in [('accuracy',y.mean()),('mean_tokens',np.mean([r['length'] for r in data])),('natural',np.mean([r['finish']=='stop' for r in data])),('capped',np.mean([r['finish']=='length' for r in data])),('missing',np.mean([not r['answer'] for r in data]))]:
                np.testing.assert_allclose(stats[key],val)
            for budget,val in stats['budgets'].items():
                np.testing.assert_allclose(val,np.mean([r['budget_accuracy'][budget] for r in data]))
            per_question[f'{task}/{state}']=y.sum(1).tolist()
            scores.append(y.mean(1))
        d=scores[1]-scores[0]
        boot=100*d[rng.integers(n,size=(10000,n))].mean(1)
        np.testing.assert_allclose(np.percentile(boot,[2.5,97.5]),report[task]['ci_pp'])
        np.testing.assert_allclose(100*d.mean(),report[task]['diff_pp'])
        if task!='math500':
            draws.append(boot)
    np.testing.assert_allclose(np.percentile(np.mean(draws,axis=0),[2.5,97.5]),report['competition_macro']['ci_pp'])
    write('trajectory_manifest.json',index)
    write('correct_counts_by_question.json',per_question)
    shutil.copyfile(root/'final.json',out/'final.json')
    return report,runs


if __name__=='__main__':
    weight_hashes={s:{p.name:sha(p) for p in path.glob('*.safetensors')} for s,path in zip(states,(root.parent/'selfrl-opd/student',root/'export50'))}
    grader_sha=sha(Path('/mnt/data/ForkAudit/math-opsd/source/eval/evaluate_math.py'))
    main()

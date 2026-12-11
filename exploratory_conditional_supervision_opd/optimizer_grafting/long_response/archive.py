"""Recheck the two exports, training receipts, frozen panel statistics and AIME answers."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from train import BASE, HERE, ROOT

sys.path.insert(0, str(HERE.parent / 'training/intermediate_aime'))
from importlib.util import module_from_spec, spec_from_file_location
spec = spec_from_file_location('previous_audit', HERE.parent / 'training/intermediate_aime/archive.py')
audit = module_from_spec(spec)
spec.loader.exec_module(audit)
from benchmark import GRADER, INSTRUCTION, graders, questions

read, sha = audit.read, audit.sha
folder = ROOT / '8192'
arms = ('adam', 'graft')
years = ('aime24', 'aime25')


def save(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def main():
    assert read(ROOT / 'complete.json') == dict(cap=8192, steps=10)
    tokenizer = AutoTokenizer.from_pretrained(BASE / 'student', local_files_only=True)
    extract, grade = graders()
    panel = read(folder / 'panel.json')
    probe = pq.read_table(BASE / 'probe.parquet').to_pylist()[:32]
    training = pq.read_table(BASE / 'train.parquet').to_pylist()
    def ids(rows):
        return {str(r['extra_info']['index']) for r in rows}
    assert len(ids(probe)) == 32 and ids(probe).isdisjoint(ids(training))
    train_text = {r['prompt'][0]['content'] for r in training}
    for p, q in zip(panel, probe, strict=True):
        assert p['qid'] == str(q['extra_info']['index']) and q['prompt'][0]['content'] not in train_text
        assert p['prompt'] == tokenizer.apply_chat_template(q['prompt'], add_generation_prompt=True)
    hold = read(folder / 'holdout.json')
    draws = np.random.default_rng(42).integers(32, size=(10000,32))
    length = np.array([len(p['answer']) for p in panel])
    for seg, weights in [('all', length), ('tail', np.maximum(length-2048,0)), ('prefix', np.minimum(length,2048))]:
        sums = {}
        summary = hold['summary'][seg]
        for arm in arms:
            rows = hold['rows'][arm]
            assert [(r['qid'],r['n']) for r in rows] == [(p['qid'],len(p['answer'])) for p in panel]
            sums[arm] = np.array([sum(r[k+'_sum'] for k in (('prefix','tail') if seg=='all' else (seg,))) for r in rows])
            np.testing.assert_allclose(summary['mean'][arm], sums[arm].sum()/weights.sum())
        diff = sums['graft']-sums['adam']
        ci = np.percentile(diff[draws].sum(1)/weights[draws].sum(1), [2.5,97.5])
        np.testing.assert_allclose(summary['paired'], [diff.sum()/weights.sum(), *ci])
        assert (summary['tokens'],summary['questions']) == (weights.sum(),(weights>0).sum())
    counts = read(folder/'aime.json')
    receipts = {'panel_sha256': sha(folder/'panel.json'), 'inputs': {f:sha(BASE/f) for f in ('train.parquet','probe.parquet')}}
    training_stats = {}
    for arm in arms:
        root = folder/arm
        assert read(root/'completed.json') == {'steps':10}
        weights = read(root/'export/verified.json')
        assert weights == {'model.safetensors':sha(root/'export/model.safetensors')}
        lengths, driver = [[json.loads(s) for s in (root/f).read_text().splitlines()] for f in ('lengths.jsonl','driver.jsonl')]
        assert [r['step'] for r in lengths] == [r['step'] for r in driver] == list(range(1,11))
        n = np.array([r['lengths'] for r in lengths])
        assert n.shape == (10,64) and n.min()>0 and n.max()<=8192
        loss = [r['data']['opd/loss_token_mean'] for r in driver]
        assert np.isfinite(loss).all()
        training_stats[arm] = dict(online_loss=loss, mean_length=n.mean(), capped=int((n==8192).sum()),
                                   tail_token_fraction=np.maximum(n-2048,0).sum()/n.sum())
        receipts[arm] = dict(weights=weights, shards={}, files={f:sha(root/f) for f in ('lengths.jsonl','driver.jsonl','argv.json')})
        for year in years:
            items = questions(year)
            prompts = [tokenizer.apply_chat_template([dict(role='user',content=q['problem']+'\n\n'+INSTRUCTION)],add_generation_prompt=True) for q in items]
            marks = {}
            receipts[arm]['shards'][year] = []
            for lane in range(4):
                f = root/'evaluation'/arm/year/f'{lane}.jsonl.gz'
                rec = read(f.with_suffix('.receipt.json'))
                assert rec['sha256']==sha(f) and rec['weight_files']==weights and rec['grader_sha256']==sha(GRADER)
                assert Path(rec['model']).resolve()==(root/'export').resolve()
                with gzip.open(f,'rt') as stream:
                    for row in map(json.loads,stream):
                        q,j = row['question'],row['sample']
                        assert q%4==lane and (q,j) not in marks and row['prompt_ids']==prompts[q] and row['seed']==1001+q
                        assert len(row['ids'])==row['length']<=38912
                        answer = extract(tokenizer.decode(row['ids'], skip_special_tokens=True))
                        assert answer==row['answer'] and grade(answer,str(items[q]['answer']))==row['correct']==row['budget_accuracy']['38912']
                        marks[q,j]=int(row['correct'])
                assert rec['rows']==12*len(range(lane,30,4))
                receipts[arm]['shards'][year].append(rec)
            assert set(marks)=={(q,j) for q in range(30) for j in range(12)}
            assert counts[year][arm]==[sum(marks[q,j] for j in range(12)) for q in range(30)]
    rng = np.random.default_rng(42)
    samples, paired = [], {}
    for year in years:
        d = np.subtract(counts[year]['graft'], counts[year]['adam'])*100/12
        samples.append(d[rng.integers(30,size=(10000,30))].mean(1))
        paired[year]=[d.mean(),*np.percentile(samples[-1],[2.5,97.5])]
    paired['macro']=[np.mean([paired[y][0] for y in years]),*np.percentile(np.mean(samples,axis=0),[2.5,97.5])]
    save('per_question.json',counts)
    save('receipts.json',receipts)
    save('holdout.json',hold)
    save('results.json',dict(training=training_stats,paired_delta_pp=paired,correct={y:{a:sum(counts[y][a]) for a in arms} for y in years}))
    print(paired)


if __name__ == '__main__':
    main()

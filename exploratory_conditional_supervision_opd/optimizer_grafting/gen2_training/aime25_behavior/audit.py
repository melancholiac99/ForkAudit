"""Audit archived generations without loading models or decoding new samples."""
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
import gzip
import hashlib
import json
import re

here = Path(__file__).resolve().parent
history = json.loads((here.parents[1] / 'training/per_question.json').read_text())['aime25']
gen2 = json.loads((here.parent / 'per_question.json').read_text())['aime25']
rates = {a: [v[0] for v in rows] for a, rows in history.items()}
rates.update(gen2)
hits = {a: [round(12*x) for x in xs] for a, xs in rates.items()}
arms = ['Base','A','GraftA','fixed','budget']
focus = [j for j in range(30) if hits['fixed'][j] < hits['GraftA'][j]]
old = Path('/mnt/data3/ForkAudit/fork-branched-opd/short-prefix-opd')
new = Path('/mnt/data5/ForkAudit/gen2-training')
sources = [(old,'B0'),(old,'short50'),(Path('/mnt/data4/ForkAudit/graft-A'),'GraftA'),
           (new/'fixed','fixed'),(new/'budget','budget')]
out = {'declining_questions_zero_based':focus,'groups':{},'shards':{}}
answers = next(Path('/mnt/data/ForkAudit/math-opsd/datasets/aime25/data').glob('*.parquet'))
gold = dict(enumerate(map(int,pq.read_table(answers,columns=['answer'])['answer'].to_pylist())))
assert len(gold)==30
for arm,(root,label) in zip(arms,sources):
    rows = {}
    digests = []
    for lane in range(4):
        path = root/'evaluation'/label/'aime25'/f'{lane}.jsonl.gz'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == json.loads(path.with_suffix('.receipt.json').read_text())['sha256']
        digests.append(digest)
        with gzip.open(path,'rt') as f:
            for line in f:
                r = json.loads(line)
                q,k = r['question'],r['sample']
                assert q%4 == lane and (q,k) not in rows and r['correct']==r['budget_accuracy']['38912']
                rows[q,k] = r
    assert set(rows)=={(q,k) for q in range(30) for k in range(12)}
    assert [sum(rows[q,k]['correct'] for k in range(12)) for q in range(30)] == hits[arm]
    out['shards'][arm] = digests
    for (q,k),r in rows.items():
        if r['correct'] and re.fullmatch(r'\d+',r['answer']):
            value=int(r['answer'])
            assert gold[q]==value
    for group,questions in [('all',range(30)),('declines',focus)]:
        count = Counter()
        for (q,k),r in rows.items():
            if q not in questions: continue
            count['responses']+=1
            count['correct']+=r['correct']
            if r['correct']: continue
            count['wrong']+=1
            count['wrong_missing_answer']+=not bool(r['answer'])
            count['wrong_length_stop']+=r['finish']=='length'
            count['earlier_budget_correct_final_wrong']+=any(r['budget_accuracy'].values())
            if q in focus:
                assert q in gold
                boxed=re.findall(r'\\boxed\s*\{\s*(\d+)\s*\}',r['text'])
                count['wrong_with_correct_numeric_box_anywhere']+=any(int(v)==gold[q] for v in boxed)
            count['wrong_tokens']+=r['length']
        out['groups'].setdefault(group,{})[arm]=dict(count)
out['hits']=hits
out['coverage']={a:[q for q,v in enumerate(hits[a]) if v] for a in arms}
print(json.dumps(out,indent=2))

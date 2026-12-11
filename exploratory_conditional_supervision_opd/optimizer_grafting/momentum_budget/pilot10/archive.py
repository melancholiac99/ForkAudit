"""Rebuild the step-10 tables from the pilot directory passed on the command line."""
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

out = Path(__file__).resolve().parent
root = Path(sys.argv[1])
experiment = out.parents[1]
reference = json.loads((experiment / 'training/intermediate_aime/per_question.json').read_text())
with (experiment / 'gen2_training/fixed_prefix_endpoint/fixed_prefix.csv').open() as source:
    base = {r['qid']: float(r['loss']) for r in csv.DictReader(source) if r['arm'] == 'base'}
fixed = json.loads((root / 'fixed10.json').read_text())
with (out / 'fixed_prefix.csv').open('w') as file:
    writer = csv.writer(file)
    writer.writerow(['arm', 'qid', 'base_loss', 'gain', 'loss'])
    for arm, rows in fixed.items():
        assert len(rows) == len(base) == 32 and {r['qid'] for r in rows} == base.keys()
        for r in rows:
            writer.writerow([arm, r['qid'], base[r['qid']], r['gain'], base[r['qid']] - r['gain']])
        print(arm, mean(base[r['qid']] - r['gain'] for r in rows))
receipts = {}
with (out / 'aime.csv').open('w') as file:
    writer = csv.writer(file)
    writer.writerow(['benchmark', 'question_index', 'samples_per_arm', 'momentum_correct', 'grafting_correct'])
    for year in ('aime24', 'aime25'):
        answers = {}
        for shard in range(4):
            path = root / 'evaluation/10' / year / f'{shard}.jsonl.gz'
            receipt = json.loads(path.with_suffix('.receipt.json').read_text())
            assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt['sha256']
            receipts[f'{year}/{shard}'] = receipt
            with gzip.open(path, 'rt') as stream:
                rows = list(map(json.loads, stream))
            assert len(rows) == receipt['rows']
            for row in rows:
                q, sample = row['question'], row['sample']
                assert hashlib.sha256(json.dumps(row['prompt_ids']).encode()).hexdigest() == reference['prompt_sha256'][year][q]
                assert (q, sample) not in answers and type(row['correct']) is bool
                answers[q, sample] = row['correct']
        assert len(answers) == 360
        for q in range(30):
            hits = [v for (qid, _), v in answers.items() if qid == q]
            assert len(hits) == 12
            writer.writerow([year, q, 12, sum(hits), reference['correct'][year]['G10'][q]])
        print(year, sum(answers.values()))
assert len({r['grader_sha256'] for r in receipts.values()}) == 1
assert len({json.dumps(r['weight_files'], sort_keys=True) for r in receipts.values()}) == 1
(out / 'receipts.json').write_text(json.dumps(receipts, indent=2) + '\n')

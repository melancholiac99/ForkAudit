import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'eval-step10'))
from grade_aime import correct

STEPS = (10, 25, 50)
YEARS = (2024, 2025)
EXPECTED = {(year, q, s) for year in YEARS for q in range(30) for s in range(12)}


def panel(directory, arm):
    rows = {}
    for path in sorted(directory.glob(f'{arm}-[01]-[0-9][0-9][0-9].jsonl.gz')):
        with gzip.open(path, 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                key = row['year'], row['question'], row['sample']
                assert key not in rows and row['seed'] == 1001 + key[1]
                assert 0 <= row['length'] == len(row['ids']) <= 38912
                rows[key] = row
    assert rows.keys() == EXPECTED
    counts = {}
    for year in YEARS:
        counts[year] = np.array([
            sum(correct(rows[year, q, s]['answer'], rows[year, q, s]['gold']) for s in range(12))
            for q in range(30)
        ])
    flat = list(rows.values())
    summary = {
        'correct': int(sum(map(sum, counts.values()))),
        'total': len(flat),
        'average_tokens': float(np.mean([r['length'] for r in flat])),
        'missing_boxed_answer': sum(not r['answer'] for r in flat),
        'length_capped': sum(r['stop'] == 'length' for r in flat),
        'normal_stop': sum(r['stop'] == 'stop' for r in flat),
        'finish_reasons': {reason: sum(r['stop'] == reason for r in flat)
                           for reason in sorted({r['stop'] for r in flat})},
        'per_question_correct': {year: counts[year].tolist() for year in YEARS},
    }
    return summary, counts, {key: row['gold'] for key, row in rows.items()}


def compare(left, right):
    rng = np.random.default_rng(42)
    differences = {y: (left[y] - right[y]) / 12 for y in YEARS}
    bootstrap = sum(d[rng.integers(len(d), size=(10000, len(d)))].mean(axis=1)
                    for d in differences.values()) / len(YEARS)
    return {'delta': float(np.mean([d.mean() for d in differences.values()])),
            'ci95': np.percentile(bootstrap, [2.5, 97.5]).tolist()}


def main():
    result = {}
    counts = {}
    result['base'], counts['base'], gold = panel(ROOT / 'answer-budget' / 'base-eval', 'base')
    old = ROOT.parent / 'qwen3-grafting-gen1-nvlink-20261211-135026' / 'eval-step10'
    evaluations = [('2048_step10', old), *((f'7168_step{step}', ROOT / f'eval-step{step}') for step in STEPS)]
    for label, directory in evaluations:
        result[label] = {}
        counts[label] = {}
        for arm in ('adam', 'graft'):
            entry, observed, observed_gold = panel(directory, arm)
            assert observed_gold == gold
            entry['minus_base'] = compare(observed, counts['base'])
            result[label][arm] = entry
            counts[label][arm] = observed
        result[label]['graft_minus_adam'] = compare(counts[label]['graft'], counts[label]['adam'])
    old_gap = {y: counts['2048_step10']['graft'][y] - counts['2048_step10']['adam'][y] for y in YEARS}
    new_gap = {y: counts['7168_step10']['graft'][y] - counts['7168_step10']['adam'][y] for y in YEARS}
    result['step10_budget_changes'] = {
        arm: compare(counts['7168_step10'][arm], counts['2048_step10'][arm])
        for arm in ('adam', 'graft')
    }
    result['step10_budget_interaction'] = compare(new_gap, old_gap)
    result['within_arm_changes'] = {}
    for start, end in ((10, 25), (25, 50), (10, 50)):
        early, late = (counts[f'7168_step{step}'] for step in (start, end))
        adam = {y: late['adam'][y] - early['adam'][y] for y in YEARS}
        graft = {y: late['graft'][y] - early['graft'][y] for y in YEARS}
        result['within_arm_changes'][f'{start}_to_{end}'] = {
            'adam': compare(late['adam'], early['adam']),
            'graft': compare(late['graft'], early['graft']),
            'grafting_gain_minus_adamw_gain': compare(graft, adam),
        }
    path = ROOT / 'aime-learning-curve.json'
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


if __name__ == '__main__':
    main()

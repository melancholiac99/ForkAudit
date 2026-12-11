import argparse
import collections
import json
from pathlib import Path

import numpy as np

YEARS = (2024, 2025)
KEYS = {(year, question, sample) for year in YEARS for question in range(30) for sample in range(12)}
LENGTH_BINS = ((1, 4096), (4097, 8192), (8193, 16384), (16385, 24576), (24577, 38912))


def read(path):
    rows = json.loads(path.read_text())['records']['graft']
    indexed = {(r['year'], r['question'], r['sample']): r for r in rows}
    assert indexed.keys() == KEYS and len(rows) == len(KEYS)
    return indexed


def per_panel(rows):
    totals = {}
    for label, group in [('all', list(rows.values())),
                         *((str(y), [r for key, r in rows.items() if key[0] == y]) for y in YEARS),
                         ('correct', [r for r in rows.values() if r['correct']]),
                         ('incorrect', [r for r in rows.values() if not r['correct']])]:
        lengths = [r['length'] for r in group]
        totals[label] = {
            'n': len(group),
            'correct': sum(r['correct'] for r in group),
            'mean_tokens': float(np.mean(lengths)),
            'q10_median_q90_tokens': np.percentile(lengths, [10, 50, 90]).tolist(),
            'finish_reasons': dict(collections.Counter(r['stop'] for r in group)),
            'missing_box': sum(not r['answer'] for r in group),
            'median_repeat_16gram': float(np.median([r['repeat_16gram'] for r in group])),
            'median_tail_repeat_16gram': float(np.median([r['tail_repeat_16gram'] for r in group])),
        }
    totals['length_bins'] = {}
    for lo, hi in LENGTH_BINS:
        group = [r for r in rows.values() if lo <= r['length'] <= hi]
        totals['length_bins'][f'{lo}-{hi}'] = {
            'n': len(group), 'correct': sum(r['correct'] for r in group),
            'median_repeat_16gram': float(np.median([r['repeat_16gram'] for r in group])) if group else None,
        }
    return totals


def compare(short, long):
    generator = np.random.default_rng(42)
    draws = {year: generator.integers(30, size=(10000, 30)) for year in YEARS}

    def paired(metric):
        values = {}
        for year in YEARS:
            values[year] = np.array([
                np.mean([float(metric(long[year, i, s])) - float(metric(short[year, i, s]))
                         for s in range(12)])
                for i in range(30)
            ])
        boots = sum(values[y][draws[y]].mean(axis=1) for y in YEARS) / len(YEARS)
        point = float(np.mean([v.mean() for v in values.values()]))
        return {'mean': point, 'ci95': np.percentile(boots, [2.5, 97.5]).tolist()}

    by_question = []
    for year in YEARS:
        for index in range(30):
            rows = ([arm[year, index, sample] for sample in range(12)] for arm in (short, long))
            x, y = rows
            by_question.append(dict(year=year, question=index, correct_2048=sum(r['correct'] for r in x),
                                    correct_7168=sum(r['correct'] for r in y),
                                    mean_tokens_2048=float(np.mean([r['length'] for r in x])),
                                    mean_tokens_7168=float(np.mean([r['length'] for r in y]))))
    return dict(
        length_delta=paired(lambda row: row['length']),
        accuracy_delta=paired(lambda row: row['correct']),
        cap_delta=paired(lambda row: row['stop'] == 'length'),
        missing_delta=paired(lambda row: not row['answer']),
        by_question=by_question,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--short', type=Path, required=True)
    p.add_argument('--long', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    short, long = read(args.short), read(args.long)
    assert all(short[key]['gold'] == long[key]['gold'] for key in KEYS)
    result = {'graft_2048': per_panel(short), 'graft_7168': per_panel(long), 'paired': compare(short, long)}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()

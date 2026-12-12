import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

import numpy as np
from transformers import AutoTokenizer

from grade_aime import correct

BUDGETS = (512, 1024, 2048, 4096, 7168, 8192, 16384, 24576, 38912)
YEARS = (2024, 2025)
EXPECTED = {(year, question, sample) for year in YEARS for question in range(30) for sample in range(12)}
BOX = re.compile(r'\\boxed\{')


def boxes(text):
    for match in BOX.finditer(text):
        start = match.end()
        depth = 1
        for position in range(start, len(text)):
            depth += (text[position] == '{') - (text[position] == '}')
            if depth == 0:
                yield position + 1, text[start:position].strip()
                break


def measures(rows, tokenizer):
    metrics = {
        name: {year: np.zeros((30, len(BUDGETS)), dtype=int) for year in YEARS}
        for name in ('ever_correct_box', 'last_completed_box_correct', 'ended_correct')
    }
    stats = Counter()
    for (year, question, _), row in sorted(rows.items()):
        ids = row['ids']
        assert len(ids) == row['length'] <= BUDGETS[-1]
        full_text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        final_correct = correct(row['answer'], row['gold'])
        full_boxes = list(boxes(full_text))
        stats['stored_correct'] += final_correct
        stats['full_last_box_grade_differs_from_stored'] += bool(
            full_boxes and correct(full_boxes[-1][1], row['gold'])
        ) != final_correct
        found_correct = any(correct(answer, row['gold']) for _, answer in full_boxes)
        stats['correct_box_then_final_wrong'] += found_correct and not final_correct
        stats['length_capped'] += row['stop'] == 'length'
        first = None
        if found_correct:
            end = next(end for end, answer in full_boxes if correct(answer, row['gold']))
            lo, hi = 1, len(ids)
            while lo < hi:
                midpoint = (lo + hi) // 2
                if tokenizer.decode(ids[:midpoint], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False).startswith(full_text[:end]):
                    hi = midpoint
                else:
                    lo = midpoint + 1
            first = lo

        for index, budget in enumerate(BUDGETS):
            prefix = full_text if len(ids) <= budget else tokenizer.decode(
                ids[:budget], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            completed = full_boxes if len(ids) <= budget else list(boxes(prefix))
            last_correct = bool(completed and correct(completed[-1][1], row['gold']))
            ever_correct = any(correct(answer, row['gold']) for _, answer in completed)
            assert ever_correct == (first is not None and first <= budget), (year, question, budget)
            metrics['ever_correct_box'][year][question, index] += ever_correct
            metrics['last_completed_box_correct'][year][question, index] += last_correct
            metrics['ended_correct'][year][question, index] += len(ids) <= budget and final_correct
    return metrics, dict(stats)


def read_rows(directory, arm):
    rows = {}
    for path in sorted(directory.glob(f'{arm}-[01]-[0-9][0-9][0-9].jsonl.gz')):
        with gzip.open(path, 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                key = row['year'], row['question'], row['sample']
                assert key not in rows, key
                assert row['seed'] == 1001 + key[1]
                rows[key] = row
    assert rows.keys() == EXPECTED, (directory, arm, len(rows))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--group', action='append', nargs=3, metavar=('LABEL', 'DIRECTORY', 'ARM'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    output = {'budgets': BUDGETS, 'samples_per_question': 12, 'arms': {}, 'comparisons': {}}
    results = {}
    gold = None
    rng = np.random.default_rng(42)
    draws = {year: rng.integers(30, size=(10000, 30)) for year in YEARS}
    for label, directory, arm in args.group:
        rows = read_rows(Path(directory), arm)
        current_gold = {key: row['gold'] for key, row in rows.items()}
        if gold is None:
            gold = current_gold
        assert gold == current_gold
        metrics, stats = measures(rows, tokenizer)
        output['arms'][label] = {
            'counts': {m: sum(by_year.values()).sum(axis=0).tolist() for m, by_year in metrics.items()},
            'per_question': {m: {y: a.tolist() for y, a in ys.items()} for m, ys in metrics.items()},
            'checks': stats,
        }
        results[label] = metrics
        print(label, stats, flush=True)
    for i, first in enumerate(results):
        for second in list(results)[:i]:
            comparison = {}
            for metric, by_year in results[first].items():
                d = {year: (by_year[year] - results[second][metric][year]) / 12 for year in YEARS}
                diff = sum(x.mean(axis=0) for x in d.values()) / len(YEARS)
                bootstrap = sum(d[y][draws[y]].mean(axis=1) for y in YEARS) / len(YEARS)
                comparison[metric] = {'delta': diff.tolist(),
                                      'ci95': np.percentile(bootstrap, [2.5, 97.5], axis=0).T.tolist()}
            output['comparisons'][f'{first}_minus_{second}'] = comparison
    tmp = args.output.with_suffix('.partial')
    tmp.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    tmp.replace(args.output)


if __name__ == '__main__':
    main()

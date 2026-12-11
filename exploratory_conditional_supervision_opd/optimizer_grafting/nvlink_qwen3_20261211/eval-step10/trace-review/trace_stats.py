import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re

import numpy as np
from transformers import AutoTokenizer

from grade_aime import correct

PATTERNS = {
    'check': re.compile(r'\b(?:double[- ]check|cross[- ]check|sanity check|let[’\']s check|to verify|let me (?:verify|check))\b', re.I),
    'restart': re.compile(r'\b(?:another (?:way|approach|method)|different approach|start over|rethink|let me try again)\b', re.I),
    'correction': re.compile(r'\b(?:wait|actually|mistake|error|wrong)\b', re.I),
    'budget_language': re.compile(r'\b(?:running out of (?:time|tokens)|time (?:is )?running out|token (?:limit|budget))\b', re.I),
}


def features(ids, text):
    n = 16
    seen = set()
    copies = []
    for index in range(len(ids) - n + 1):
        span = tuple(ids[index:index+n])
        copies.append(span in seen)
        seen.add(span)
    tail = copies[-2048:]
    result = dict(repeat_16gram=float(np.mean(copies)) if copies else 0.0,
                  tail_repeat_16gram=float(np.mean(tail)) if tail else 0.0)
    result['language_markers'] = {name: len(pattern.findall(text)) for name, pattern in PATTERNS.items()}
    return result


def summarize(rows):
    return {
        'n': len(rows),
        'median_tokens': float(np.median([r['length'] for r in rows])),
        'median_repeat_16gram': float(np.median([r['repeat_16gram'] for r in rows])),
        'median_tail_repeat_16gram': float(np.median([r['tail_repeat_16gram'] for r in rows])),
        'tail_majority_repeated': sum(r['tail_repeat_16gram'] > .5 for r in rows),
        'length_capped': sum(r['stop'] == 'length' for r in rows),
        'missing_box': sum(not r['answer'] for r in rows),
        'with_marker': dict(Counter(name for r in rows for name, count in r['language_markers'].items() if count)),
    }



def lengths_by_outcome(records):
    length_bins = ((0, 4096), (4097, 8192), (8193, 38912))
    bins, differences = {}, {}
    for arm, rows in records.items():
        bins[arm] = {}
        for low, high in length_bins:
            selected = [row for row in rows if low <= row['length'] <= high]
            bins[arm][f'{low}-{high}'] = dict(total=len(selected), correct=sum(r['correct'] for r in selected))
        groups = defaultdict(lambda: defaultdict(list))
        for row in rows:
            groups[row['year'], row['question']][row['correct']].append(row['length'])
        differences[arm] = {key: float(np.median(values[False]) - np.median(values[True]))
                            for key, values in groups.items() if len(values) == 2}
    common = sorted(differences['adam'].keys() & differences['graft'].keys())
    same_questions = {
        arm: {
            'questions': len(common),
            'incorrect_longer': sum(by_question[key] > 0 for key in common),
            'median_incorrect_minus_correct_tokens': float(np.median([by_question[key] for key in common]))
            if common else None,
        }
        for arm, by_question in differences.items()
    }
    return {'length_bins': bins, 'common_mixed_questions': same_questions}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    expected = {(y, q, s) for y in (2024, 2025) for q in range(30) for s in range(12)}
    summaries, records, gold_sets = {}, {}, {}
    for arm in ('adam', 'graft'):
        gold = {}
        rows = []
        for path in sorted(args.eval.glob(f'{arm}-[01]-[0-9][0-9][0-9].jsonl.gz')):
            with gzip.open(path, 'rt') as stream:
                for line in stream:
                    row = json.loads(line)
                    key = (row['year'], row['question'], row['sample'])
                    assert key not in gold and row['seed'] == 1001+key[1]
                    gold[key] = row['gold']
                    ids = row.pop('ids')
                    assert row['length'] == len(ids) <= 38912
                    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    row['correct'] = correct(row['answer'], row['gold'])
                    row.update(features(ids, text))
                    rows.append(row)
        assert gold.keys() == expected
        gold_sets[arm] = gold
        records[arm] = rows
        groups = {
            'all': rows, 'correct': [r for r in rows if r['correct']],
            'incorrect': [r for r in rows if not r['correct']],
            'capped': [r for r in rows if r['stop'] == 'length'],
            '4k_to_8k': [r for r in rows if 4096 <= r['length'] < 8192],
            '8k_to_16k': [r for r in rows if 8192 <= r['length'] < 16384],
            '16k_to_32k': [r for r in rows if 16384 <= r['length'] < 32768],
        }
        summaries[arm] = {label: summarize(group) for label, group in groups.items()}
        print(arm, json.dumps(summaries[arm], ensure_ascii=False), flush=True)
    assert gold_sets['adam'] == gold_sets['graft']
    args.output.write_text(json.dumps({'summary': summaries, **lengths_by_outcome(records), 'records': records}, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()

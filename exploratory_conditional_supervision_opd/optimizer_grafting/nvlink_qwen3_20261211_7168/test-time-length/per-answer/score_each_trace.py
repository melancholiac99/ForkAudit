import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from grade_aime import correct

BUDGETS = (4096, 7168, 8192, 16384, 24576)
YEARS = (2024, 2025)
EXPECTED = {(y, q, s) for y in YEARS for q in range(30) for s in range(12)}
BOX_START = re.compile(r'\\boxed\{')


def boxes(text):
    for match in BOX_START.finditer(text):
        depth = 1
        for i in range(match.end(), len(text)):
            depth += (text[i] == '{') - (text[i] == '}')
            if depth == 0:
                yield i + 1, text[match.end():i].strip()
                break


def token_position(tokenizer, ids, full_prefix):
    lo, hi = 1, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if tokenizer.decode(ids[:mid], skip_special_tokens=True).startswith(full_prefix):
            hi = mid
        else:
            lo = mid + 1
    if not tokenizer.decode(ids[:lo], skip_special_tokens=True).startswith(full_prefix):
        raise ValueError('Decoded token prefix does not contain end of box')
    return lo


def analyze(row, tokenizer, repeats):
    ids = row['ids']
    text = tokenizer.decode(ids, skip_special_tokens=True)
    candidates = [(offset, answer, correct(answer, row['gold'])) for offset, answer in boxes(text)]
    first = token_position(tokenizer, ids, text[:candidates[0][0]]) if candidates else None
    first_right = next((offset for offset, _, right in candidates if right), None)
    first_correct = token_position(tokenizer, ids, text[:first_right]) if first_right is not None else None
    r = {key: row[key] for key in ('year', 'question', 'sample', 'seed', 'length', 'stop')}
    assert r['length'] == len(ids) <= 38912
    r.update(
        final_correct=correct(row['answer'], row['gold']),
        first_box_token=first,
        first_correct_box_token=first_correct,
        closed_boxes=len(candidates),
        distinct_box_strings=len({answer for _, answer, _ in candidates}),
        wrong_box_before_correct=(first is not None and first_correct is not None and not candidates[0][2]),
        first_box_correct=bool(candidates and candidates[0][2]),
        last_closed_box_correct=bool(candidates and candidates[-1][2]),
        exact_repeat_16gram=repeats['repeat_16gram'],
        exact_tail_repeat_16gram=repeats['tail_repeat_16gram'],
    )
    assert r['final_correct'] == r['last_closed_box_correct']
    assert r['final_correct'] == row['correct']
    return r


def load(directory, stats_path, tokenizer):
    output = {}
    stats = json.loads(stats_path.read_text())['records']['graft']
    repeats = {(r['year'], r['question'], r['sample']): r for r in stats}
    gold = {}
    for shard in sorted(directory.glob('graft-[01]-[0-9][0-9][0-9].jsonl.gz')):
        with gzip.open(shard, 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                key = row['year'], row['question'], row['sample']
                assert key not in output and row['seed'] == 1001 + key[1]
                gold[key] = row['gold']
                output[key] = analyze(row, tokenizer, repeats[key])
    assert output.keys() == EXPECTED
    return output, gold


def by_budget(rows, budget):
    count = Counter()
    for row in rows:
        first = row['first_correct_box_token']
        if first is not None and first <= budget:
            count['already_correct_box'] += 1
        elif row['length'] <= budget:
            count['ended_without_correct_box'] += 1
        else:
            count['still_generating_no_correct_box'] += 1
            if first is not None:
                count['later_first_correct_box'] += 1
    pending = count['still_generating_no_correct_box']
    later = count['later_first_correct_box']
    return dict(count, still_generating_no_correct_box=pending, later_first_correct_box=later,
                conditional_later_correct=later / pending if pending else None)


def summarize(rows):
    counts = {
        'total': len(rows),
        'final_correct': sum(row['final_correct'] for row in rows),
        'wrong_box_before_correct': sum(row['wrong_box_before_correct'] for row in rows),
        'correct_box_then_final_wrong': sum(row['first_correct_box_token'] is not None
                                           and not row['final_correct'] for row in rows),
        'no_closed_box': sum(row['closed_boxes'] == 0 for row in rows),
    }
    by_year = {
        str(year): {str(b): by_budget([r for r in rows if r['year'] == year], b) for b in BUDGETS}
        for year in YEARS
    }
    return {'counts': counts, 'budgets': {str(b): by_budget(rows, b) for b in BUDGETS}, 'years': by_year}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--short', type=Path, required=True)
    parser.add_argument('--long', type=Path, required=True)
    parser.add_argument('--short-stats', type=Path, required=True)
    parser.add_argument('--long-stats', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replay', type=Path, required=True)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    a, gold_a = load(args.short, args.short_stats, tok)
    b, gold_b = load(args.long, args.long_stats, tok)
    assert gold_a == gold_b
    arms = {'2048': a, '7168': b}
    replay = json.loads(args.replay.read_text())
    result = {arm: summarize(list(data.values())) for arm, data in arms.items()}
    for arm, values in result.items():
        assert values['counts']['final_correct'] == replay['arms'][f'graft_{arm}']['checks']['stored_correct']
        for budget in BUDGETS:
            index = replay['budgets'].index(budget)
            assert values['budgets'][str(budget)]['already_correct_box'] == (
                replay['arms'][f'graft_{arm}']['counts']['ever_correct_box'][index]
            )
    decompositions = {}
    for budget in BUDGETS:
        old, new = (result[arm]['budgets'][str(budget)] for arm in arms)
        old_n, new_n = [x['still_generating_no_correct_box'] for x in (old, new)]
        old_p, new_p = [x['conditional_later_correct'] for x in (old, new)]
        component_n = (new_n - old_n) * (new_p + old_p) / 2
        component_p = (new_p - old_p) * (new_n + old_n) / 2
        delta = new['later_first_correct_box'] - old['later_first_correct_box']
        assert np.isclose(component_n + component_p, delta)
        decompositions[str(budget)] = {
            'late_first_correct_box_delta': delta,
            'fewer_remaining_trajectories_component': component_n,
            'lower_conditional_conversion_component': component_p,
        }
    result['late_success_descriptive_decomposition'] = decompositions
    result['matched_sample_outcomes'] = {
        'both_correct': sum(a[k]['final_correct'] and b[k]['final_correct'] for k in EXPECTED),
        'only_2048_correct': sum(a[k]['final_correct'] and not b[k]['final_correct'] for k in EXPECTED),
        'only_7168_correct': sum(not a[k]['final_correct'] and b[k]['final_correct'] for k in EXPECTED),
        'both_incorrect': sum(not a[k]['final_correct'] and not b[k]['final_correct'] for k in EXPECTED),
        'only_2048_correct_7168_longer': sum(a[k]['final_correct'] and not b[k]['final_correct'] and
                                              b[k]['length'] > a[k]['length'] for k in EXPECTED),
    }
    with (args.output/'per-answer.csv').open('w', newline='') as stream:
        sample = next(iter(a.values()))
        writer = csv.DictWriter(stream, fieldnames=['training_cap', *sample])
        writer.writeheader()
        for arm, rows in arms.items():
            for key in sorted(rows):
                writer.writerow(dict(training_cap=arm, **rows[key]))
    (args.output/'per-answer-summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'8192': {k: result[k]['budgets']['8192'] for k in arms},
                      'decomposition': decompositions['8192'], 'matched': result['matched_sample_outcomes']}, indent=2))


if __name__ == '__main__':
    main()

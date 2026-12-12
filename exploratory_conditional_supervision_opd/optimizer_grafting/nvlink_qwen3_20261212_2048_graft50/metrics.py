import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'eval-step50'))
from grade_aime import correct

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

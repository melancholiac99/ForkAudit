"""Report the first fixed block when all three arms have saved every question."""
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path('/mnt/data5/ForkAudit/cross-supervision-subspaces/long_budget')
manifest = json.loads((HERE / 'manifest.json').read_text())
ids = manifest['ids'][:8]
arms = manifest['arms']
mid, end = (manifest['budgets'].index(n) for n in (16384, 32768))
paths = {(arm, i): OUT / f'{arm}-{i}.json' for arm in arms for i in ids}
while not all(p.exists() for p in paths.values()):
    time.sleep(30)
rows = {key: json.loads(p.read_text()) for key, p in paths.items()}
for (arm, i), row in rows.items():
    assert (row['arm'], row['id']) == (arm, i)
    assert row['prompt'] == rows['nativeA', i]['prompt']
    assert len(row['correct']) == len(row['answers']) == len(manifest['budgets'])
    assert row['stopped'] or len(row['tokens']) == 32768

def outcome(i, budget):
    return int(rows['G_matched', i]['correct'][budget]) - int(rows['oracle', i]['correct'][budget])

result = {'ids': ids, 'arms': {}, 'g_minus_oracle': {}}
for arm in arms:
    batch = [rows[arm, i] for i in ids]
    result['arms'][arm] = {
        'correct_counts_by_budget': [sum(r['correct'][j] for r in batch) for j in range(3)],
        'missing_at_16k_then_correct': [r['id'] for r in batch if not r['answers'][mid] and r['correct'][end]],
        'wrong_answer_at_16k_then_correct': [r['id'] for r in batch if r['answers'][mid] and not r['correct'][mid] and r['correct'][end]],
        'correct_at_16k_then_lost': [r['id'] for r in batch if r['correct'][mid] and not r['correct'][end]],
        'tokens_after_16k': sum(max(0,len(r['tokens'])-16384) for r in batch),
        'total_tokens': sum(len(r['tokens']) for r in batch),
    }
for label, j in [('16k', mid), ('32k', end)]:
    result['g_minus_oracle'][label] = {k:[i for i in ids if outcome(i,j)==v]
                                        for k,v in [('G_only',1), ('A16_only',-1), ('tie',0)]}
result['changed_pair_outcomes'] = [{'id':i, 'at_16k':outcome(i,mid), 'at_32k':outcome(i,end)}
                                   for i in ids if outcome(i,mid)!=outcome(i,end)]
tmp = OUT / 'first_eight.tmp'
tmp.write_text(json.dumps(result, indent=2)+'\n')
tmp.replace(OUT / 'first_eight.json')

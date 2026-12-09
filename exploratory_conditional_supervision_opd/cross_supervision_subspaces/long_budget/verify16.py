"""Independently score every archived prefix and verify paired prompt identity."""
import gzip
import hashlib
import json
from run import HERE, OUT, BASE, AutoTokenizer, answers_at_budgets, graders, questions

manifest = json.loads((HERE/'manifest.json').read_text())
ids = manifest['ids']
qs = questions('math500')
assert len(set(ids)) == 64 and hashlib.sha256(json.dumps(qs,sort_keys=True).encode()).hexdigest() == manifest['questions_sha256']
extract, grade = graders()
tok = AutoTokenizer.from_pretrained(BASE)
dest = HERE/'rows16'
dest.mkdir(exist_ok=True)
for arm in manifest['arms']:
    for block in range(8):
        lines = []
        for i in ids[block*8:block*8+8]:
            row = json.loads((OUT/'cap16'/f'{arm}-{i}.json').read_text())
            assert row['arm']==arm and row['id']==i
            assert row['prompt']==json.loads((OUT/'cap16'/f'nativeA-{i}.json').read_text())['prompt']
            assert 0<len(row['tokens'])<=16384 and (row['stopped'] or len(row['tokens'])==16384)
            ans = answers_at_budgets(tok,row['tokens'],[4096,16384],extract)
            assert ans==row['answers'] and [bool(a and grade(a,str(qs[i]['answer']))) for a in ans]==row['correct']
            lines.append(json.dumps(row,separators=(',',':'),ensure_ascii=False))
        (dest/f'{arm}-{block}.jsonl.gz').write_bytes(gzip.compress(('\n'.join(lines)+'\n').encode(),mtime=0))
print('192 paired token records regraded; 24 archives written.')

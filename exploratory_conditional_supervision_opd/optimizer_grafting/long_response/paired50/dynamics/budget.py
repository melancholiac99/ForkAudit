import json,gzip,hashlib
from extract import ROOT,HERE
result={}
for arm in ('adam25','graft50'):
 for step in (25,50):
  for year in ('aime24','aime25'):
   folder=ROOT/arm/'evaluation'/str(step)/year
   if len(list(folder.glob('*receipt.json')))!=4: continue
   rows=[]
   for receipt in sorted(folder.glob('*receipt.json')):
    p=receipt.with_suffix('').with_suffix('.gz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(receipt.read_text())['sha256']
    with gzip.open(p,'rt') as stream:
     for line in stream:
      r=json.loads(line); rows.append((r['question'],r['sample'],r['length'],r['budget_accuracy']))
   assert len(rows)==len({r[:2] for r in rows})==360
   result[f'{arm}/{step}/{year}']=dict(mean_generated_tokens=sum(r[2] for r in rows)/360,
        accuracy_at_budget={k:sum(r[3][k] for r in rows)/360 for k in rows[0][3]})
(HERE/'test_compute.json').write_text(json.dumps(result,indent=2))

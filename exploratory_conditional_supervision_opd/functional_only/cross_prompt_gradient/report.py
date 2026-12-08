import json,math
from pathlib import Path

here=Path(__file__).resolve().parent
run=Path('/tmp/opd-fr-cross-prompt')
rows=[json.loads(l) for l in (run/'gram.jsonl').read_text().splitlines()]
assert [r['label'] for r in rows]==['A','A0','A1','F0','F1','R0','R1','M0','M1']
gram={}; norm={}
for row in rows:
    k=row['label']
    norm[k]=math.sqrt(row['norm2'])
    gram[k,k]=row['norm2']
    for j,v in row['dot'].items():gram[k,j]=gram[j,k]=v
old=json.loads((here.parent/'fr_gradient/base.json').read_text())
def total(a,b):
    return sum(gram[a+str(i),b+str(j)] for i in range(2) for j in range(2))
checks={a:math.sqrt(total(a,a))/old['norms'][a]-1 for a in 'AFR'}
checks['F.R']=total('F','R')/old['pairs']['R-F']['dot']-1
assert max(abs(v) for v in checks.values())<.005,checks
folds=[]
for i in range(2):
    u='A'+str(1-i)
    def get(a):return a+str(i)
    projs={};remain={};align={}
    for a in 'AFRM':
        v=get(a)
        projs[a]=gram[u,v]/norm[u]
        remain[a]=math.sqrt(norm[v]**2-projs[a]**2)
        align[a]=projs[a]/norm[v]
    dot=gram[get('F'),get('R')]
    proj=projs['F']*projs['R']
    folds.append(dict(test_fold=i,dot=dot,projected_dot=proj,remaining_dot=dot-proj,
        fraction=proj/dot,cosine=dot/(norm[get('F')]*norm[get('R')]),
        residual_cosine=(dot-proj)/(remain['F']*remain['R']),axis_projections=projs,
        norms={a:norm[get(a)] for a in 'AFRM'},residual_norms=remain,cosine_to_heldout_axis=align))
out=dict(folds=folds,recombination_relative_differences=checks,gram_rows=rows,
         split=json.loads((run/'split.json').read_text()),fingerprints=json.loads((run/'batch.json').read_text()))
(here/'results.json').write_text(json.dumps(out,indent=2)+'\n')

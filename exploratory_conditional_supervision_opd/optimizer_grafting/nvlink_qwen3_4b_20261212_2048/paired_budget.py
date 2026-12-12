"""Paired first-correct boxed answer rates at fixed generation budgets."""
import json,numpy as np
from pathlib import Path
from metrics import compare
root=Path(__file__).resolve().parent
for k in (10,25):
    d=root/f'eval-step{k}'
    panels={}
    out={}
    for arm in ('base','adam','momentum','graft'):
        f=(root/'eval-step0' if arm=='base' else d)/f'{arm}-budget.json'
        if not f.exists():continue
        raw=json.loads(f.read_text())
        r,=raw['arms'].values()
        values={int(y):np.array(counts) for y,counts in r['per_question']['ever_correct_box'].items()}
        assert all(a.shape==(30,9) for a in values.values()) and set(values)=={2024,2025}
        assert raw['samples_per_question']==12 and np.array_equal(sum(a.sum(0) for a in values.values()),r['counts']['ever_correct_box'])
        for j,budget in enumerate(raw['budgets']):
            panel=out.setdefault(budget,{})
            score={'count':r['counts']['ever_correct_box'][j],'fraction':r['counts']['ever_correct_box'][j]/720}
            for other,ydata in panels.items():
                score['minus_'+other]=compare({y:a[:,j] for y,a in values.items()},{y:a[:,j] for y,a in ydata.items()})
            panel[arm]=score
        panels[arm]=values
    if len(panels)>1:
        print(k,list(panels))
        for b,data in out.items():print(b,[x['count'] for x in data.values()])
        (d/'paired-budget.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

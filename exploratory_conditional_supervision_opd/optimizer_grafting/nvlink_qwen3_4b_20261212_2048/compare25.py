from pathlib import Path
import json,sys,numpy as np,os
from metrics import compare,panel
from results import responses,fixed_ci
root=Path(__file__).resolve().parent
os.chdir(root)
data={};scores={};intr={};fixed={}
for arm,k in [('base',0),('adam',10),('momentum',10),('adam',25),('momentum',25)]:
    label=f'{arm}_{k}'
    folder=root/f'eval-step{k}'
    result,counts,targets=panel(folder,arm)
    raw=responses(folder,arm)
    if not k:gold=targets
    assert targets==gold
    assert raw==[json.loads(x) for x in (folder/f'{arm}-responses.jsonl').read_text().splitlines()]
    saved=json.loads((folder/f'{arm}-results.json').read_text())
    assert all(saved[x] == v for x, v in json.loads(json.dumps(result)).items())
    budget=json.loads((folder/f'{arm}-budget.json').read_text())['arms'][label]
    assert budget['checks']['stored_correct']==result['correct']
    for other,c in scores.items():intr[label+' minus '+other]=compare(counts,c)
    scores[label]=counts
    vals=json.loads(Path(f'{arm}-{k}-fixed.json' if k else 'base-fixed.json').read_text())[label if k else 'base']
    if not k:base=vals
    fixed[label]=vals
    point=dict(fixed_ci(base,vals),fixed_loss=sum(x['loss_sum'] for x in vals)/44686,correct=result['correct'],macro=saved['macro'],average_tokens=saved['average_tokens'],accuracy=saved['accuracy'],macro_ci95=saved['macro_ci95'],missing=result['missing_boxed_answer'],capped=result['length_capped'],ever=budget['counts']['ever_correct_box'])
    if k:
        path=json.loads(Path(arm+'-formal/trajectory.json').read_text())
        point['train']=path[k-1]
        point['efficiency']=point['improvement']/point['train']['distance']
    data[label]=point
change=fixed_ci(fixed['adam_25'],fixed['momentum_25'])
origins = json.loads(Path('concurrency25.json').read_text())
same_concurrency = {
    year: [r['question'] for r in origins['adam'] if r['year'] == year and r['max_num_seqs'] == 64]
    for year in (2024, 2025)
}
# Use a pooled question-weighted estimate on the selected 46 questions.
# The completed-before-restart subset was selected by generation speed.
differences = {year: (scores['momentum_25'][year][q] - scores['adam_25'][year][q]) / 12
               for year, q in same_concurrency.items()}
rng = np.random.default_rng(42)
bootstrap = sum(d[rng.integers(len(d), size=(10000, len(d)))].sum(axis=1)
                for d in differences.values()) / 46
same_batch = dict(questions=same_concurrency, delta=sum(d.sum() for d in differences.values()) / 46,
                  ci95=np.quantile(bootstrap, [.025, .975]).tolist())
final = dict(results=data, paired=intr, fixed_gain_momentum_over_adam=change,
             same_concurrency_sensitivity=same_batch)
Path('comparison25.json').write_text(json.dumps(final,indent=2,allow_nan=False)+'\n')
print(intr['momentum_25 minus adam_25'],change)

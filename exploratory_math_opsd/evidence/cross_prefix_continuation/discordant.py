"""Render only disagreements with links into the evidence for mathematical review."""
import gzip
import json
from evaluate import HERE,MODELS,read

def render():
    results=read(HERE/'results.json')
    records=read(HERE/'prefixes.json')['records']
    look={r['id']:r for r in records}
    output={i:{} for i in results['discordant']}
    for model in MODELS:
        for lane in (0,1):
            path=HERE/f'continuations-{model}-{lane}.jsonl.gz'
            with gzip.open(path,'rt') as handle:
                for line in handle:
                    row=json.loads(line)
                    if row['id'] in output:
                        output[row['id']][model]=row['suffix']
    for i,items in output.items():
        r=look[i];print(i,r['problem'],r['gold'],r['prefix'][-650:])
        for model,text in items.items():
            print(model,results['per_prefix'][model][i],text[:280],text[-1250:])

if __name__=='__main__':render()

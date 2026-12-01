"""Produce exact position distributions plus question-level signed and absolute sums."""
import gzip
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
WORK=Path('/mnt/data3/ForkAudit/fork-branched-opd/clip-selection-tmp')
ids=json.loads((HERE/'inputs-0.json').read_text())['reference']['questions']
results={}
with gzip.open(HERE/'derivative_questions.jsonl.gz','wt') as output:
    for step in (0,25,50,75,100,200):
        files=[WORK/f's{step}-q{idx}.npz' for idx in ids]
        if not all(p.is_file() for p in files): continue
        chunks=[]
        error=0
        for idx,p in zip(ids,files):
            d=np.load(p)
            fields=list(d['fields'])
            a=d['values']
            error=max(error,float(d['error']))
            chunks.append(a)
            valid=a[:,fields.index('audit.fixed_valid')].astype(bool)
            for i,name in enumerate(fields):
                v=a[valid,i] if name.endswith(('.fixed_Cp','.fixed_Cq')) else a[:,i]
                print(json.dumps([step,idx,name,len(v),v.sum(),abs(v).sum()]),file=output)
        a=np.concatenate(chunks)
        assert len(a)==84647
        valid=a[:,fields.index('audit.fixed_valid')].astype(bool)
        results[step]={'max_additivity_error':error}
        for i,name in enumerate(fields):
            v=a[valid,i] if name.endswith(('.fixed_Cp','.fixed_Cq')) else a[:,i]
            av=abs(v)
            results[step][name]=dict(n=len(v),sum=v.sum(),abs_sum=av.sum(),mean=v.mean(),abs_mean=av.mean(),
                positive=float((v>0).mean()),negative=float((v<0).mean()),signed_percentiles=np.percentile(v,[0,10,25,50,75,90,99,100]).tolist(),
                abs_percentiles=np.percentile(av,[0,10,25,50,75,90,99,100]).tolist())
(HERE/'attribution.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')

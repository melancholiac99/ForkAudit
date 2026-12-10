"""Post-hoc check: can a single external supervision supply the predictive signal?"""
import numpy as np
import json
from pathlib import Path

root=Path(__file__).resolve().parent
d=np.load(root/'prompt_projections.npz')
v=np.stack([d['projections'][idx].mean(0) for idx in d['halves']])
v/=np.sqrt((v*v).mean(-1,keepdims=True)).clip(1e-30)
out={}
for source,name in enumerate(['A','C','G','F','R','mean']):
    if source==0:continue
    effects=[]
    for j in range(2):
        a=v[j,0]; y=v[1-j,0]; e=d['log_sigma']
        x=np.stack([np.ones_like(a),e,e**2,a],axis=-1)
        z=v[j,source] if source<5 else v[j,1:].mean(0)
        resid=np.stack([t-u@np.linalg.lstsq(u,t,rcond=None)[0] for t,u in zip(z,x)])
        errors=[0.,0.]
        for m in range(len(a)):
            keep=np.arange(len(a))!=m
            for k,f in enumerate((x,np.concatenate([x,resid[...,None]],axis=-1))):
                coef=np.linalg.lstsq(f[keep].reshape(-1,f.shape[-1]),y[keep].flatten(),rcond=None)[0]
                errors[k]+=np.sum((y[m]-f[m]@coef)**2)
        effects.append(1-errors[1]/errors[0])
    out[name]=effects
np.testing.assert_allclose(out['mean'],json.loads((root/'stability.json').read_text())['relative_mse_reduction'])
(root/'single_controls.json').write_text(json.dumps(out,indent=2))

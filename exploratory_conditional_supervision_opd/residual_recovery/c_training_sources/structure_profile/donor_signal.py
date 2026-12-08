from pathlib import Path
import json
import numpy as np
from measure_structure import data,auc

here=Path(__file__).resolve().parent
target=np.load(here.parent/'targets.npz')['targets']
r=np.load(here.parent/'responses.npz')
grid=np.where(target[:,4]>0)[0]
idx=grid[r['self_grid'][:,1]<0]
y=(r['trajectory'][idx,1]>0).astype(float)
signal=np.full(len(idx),np.nan)
for x in data.load():
    ids=x['ids'].numpy()
    c=x['c'].double()
    g=(c-x['lp'].double().exp()*c.sum(1,keepdim=True)).numpy()
    for k in np.where(target[idx,0]==x['q'])[0]:
        t,i,j=target[idx[k],1:4].astype(int)
        a=ids==i;b=ids==j;keep=a.any(1)&b.any(1);keep[t]=False
        if keep.any():
            signal[k]=(g[keep][a[keep]]-g[keep][b[keep]]).mean()
keep=np.isfinite(signal)
out={'covered':int(keep.sum()),'n':len(y),'auc':auc(y[keep],signal[keep],np.ones(keep.sum()))}
for key,mask in [('positive',signal>0),('nonpositive',signal<=0),('absent',~keep)]:
    out[key]=[int(y[mask].sum()),int(mask.sum())]
(here/'donor_signal.json').write_text(json.dumps(out,indent=2)+'\n')

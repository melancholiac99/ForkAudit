import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
def transform(s,g):
    a = (s/s.max(axis=-1,keepdims=True))**g
    return a * (np.linalg.norm(s,axis=-1,keepdims=True)/np.linalg.norm(a,axis=-1,keepdims=True))

def main():
    spectra = {}
    for f in sorted((HERE.parent/'spectra').glob('*.npz')):
        with np.load(f) as z:
            spectra.update({k[:-2]:z[k][:16].astype(float) for k in z.files if k.endswith('/A')})
    assert len(spectra)==198
    s=np.stack(list(spectra.values()))
    flat=transform(s,.75)
    distance=np.linalg.norm(flat-s)
    lo,hi=1.,2.
    assert np.linalg.norm(transform(s,hi)-s)>distance
    for _ in range(60):
        mid=(lo+hi)/2
        if np.linalg.norm(transform(s,mid)-s)>distance: hi=mid
        else: lo=mid
    gamma={'flat':.75,'original':1.,'sharp':(lo+hi)/2}
    stats={}
    family=np.array([k.split('.')[-2] for k in spectra])
    for name,g in gamma.items():
        t=transform(s,g)
        np.testing.assert_allclose(np.linalg.norm(t,axis=1),np.linalg.norm(s,axis=1))
        stats[name]={}
        for group in ['all',*sorted(set(family))]:
            idx=np.ones(len(s),dtype=bool) if group=='all' else family==group
            stats[name][group]=dict(distance=float(np.linalg.norm((t-s)[idx])),head4=float((t[idx,:4]**2).sum()/(t[idx]**2).sum()))
    assert abs(stats['sharp']['all']['distance']-distance)<1e-10
    (HERE/'calibration.json').write_text(json.dumps(dict(gamma=gamma,stats=stats),indent=2))
if __name__=='__main__':main()

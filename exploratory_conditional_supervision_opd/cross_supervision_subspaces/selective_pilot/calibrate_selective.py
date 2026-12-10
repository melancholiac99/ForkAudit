import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ARMS=['original','a_only','g_positive','g_negative','g_shuffle']

def scores(v,e):
    a,g=v.mean(0)
    a=a/np.sqrt(np.mean(a*a));g=g/np.sqrt(np.mean(g*g))
    x=np.stack([np.ones(16),e-e.mean(),(e-e.mean())**2],axis=1)
    def residual(y,x):return y-x@np.linalg.lstsq(x,y,rcond=None)[0]
    return residual(a,x),residual(g,np.column_stack([x,a]))

def main():
    p=np.load(HERE/'projections.npz'); rng=np.random.default_rng(20261213)
    axes=[];diag={};half=np.random.default_rng(20261212).permutation(64).reshape(2,32)
    for m,(name,e) in enumerate(zip(p['modules'],p['log_sigma'])):
        s=np.exp(e);norm=np.linalg.norm(s);v=p['values'][:,:,m]
        a,g=scores(v,e)
        perm=np.concatenate([rng.permutation(np.arange(i,i+4)) for i in range(0,16,4)])
        z=np.stack([a,g,-g,g[perm]])
        folded=[scores(v[h],e)[1] for h in half]
        valid=np.all(np.std(z,axis=1)>1e-10)
        z/=np.maximum(1e-30,np.max(np.abs(z),axis=1,keepdims=True))
        def amp(t,score):
            x=s*np.exp(t*(score-score.max()))
            return x*(norm/np.linalg.norm(x))
        cap=32
        target=min(.1,.99*min(np.linalg.norm(amp(cap,x)-s)/norm for x in z)) if valid else 0.
        params=[];amps=[s]
        for x in z:
            lo,hi=0.,cap
            for _ in range(52):
                mid=(lo+hi)/2
                if np.linalg.norm(amp(mid,x)-s)>norm*target:hi=mid
                else:lo=mid
            t=(lo+hi)/2 if target else 0.
            params.append(t);amps.append(amp(t,x))
        amps=np.stack(amps);disp=amps[1:]-s
        np.testing.assert_allclose(np.linalg.norm(amps,axis=1),norm)
        np.testing.assert_allclose(np.linalg.norm(disp,axis=1)/norm,target,atol=1e-10)
        diag[str(name)]=dict(relative_distance=target,alpha_scaled=params,shuffle=perm.tolist(),
            correlation=float(np.corrcoef(*folded)[0,1]),cosines=(disp@disp.T/max((norm*target)**2,1e-30)).tolist())
        axes.append(amps)
    np.savez_compressed(HERE/'amplitudes.npz',amplitudes=np.stack(axes),modules=p['modules'],arms=ARMS)
    (HERE/'calibration.json').write_text(json.dumps(diag,allow_nan=False))
if __name__=='__main__':main()

"""Read exact gradient Grams and streamed dot products with the opposite-fold axis."""
import importlib.metadata
import json
import math
import subprocess

import numpy as np
import torch

from common import ARMS, CACHE, HERE, ROOT, manifest, sha, write


def summarize(gram, coefficients):
    result={}
    vectors=dict(zip(ARMS,np.eye(len(ARMS))))
    for arm in ('target','weight'):
        vectors[arm+'-retained']=vectors[arm]-vectors['retained']
    for name,v in vectors.items():
        n2=float(v@gram@v)
        dot=float(v@coefficients)
        frac=dot**2/n2
        assert 0<=frac<=1.00001
        result[name]=dict(energy=n2,projected_energy=dot**2,norm=math.sqrt(n2),
                          projected_norm=abs(dot),axis_dot=dot,coverage=frac)
    return result


def pool(rows):
    out={}
    for arm in rows[0]:
        energy=sum(r[arm]['energy'] for r in rows)
        projection=sum(r[arm]['projected_energy'] for r in rows)
        out[arm]=dict(energy=energy,projected_energy=projection,coverage=projection/energy,
                      rms_norm=math.sqrt(energy/len(rows)),rms_projected_norm=math.sqrt(projection/len(rows)))
    return out


def main():
    refs=manifest()
    archived_path='exploratory_math_opsd/evidence/clip_weight_target/parameter_gradients.json'
    archived=json.loads(subprocess.check_output(['git','show',f'13c53639:{archived_path}'],cwd=HERE))
    for state,records in refs.items():
        for ref,original in zip(records,archived[state],strict=True):
            assert ref['reference']==original['global_metrics']
            assert ref['inputs']==original['input_sha256'] and ref['adapter_sha256']==original['adapter_sha256']
    asset=json.loads((ROOT/'assets.json').read_text())['model']
    weights={}
    for f in asset['files']:
        if f['rfilename'].endswith('.safetensors'):
            weights[f['rfilename']]=sha(ROOT/'models/Qwen3-1.7B'/f['rfilename'])
            assert weights[f['rfilename']]==f['lfs']['sha256']
    results=dict(model=asset['repository'],revision=asset['revision'],weights=weights,source='13c53639',
                 device=torch.cuda.get_device_name(),environment={k:importlib.metadata.version(k) for k in
                 ('torch','transformers','peft','flash-attn')},inputs=refs,states={})
    for state in ('Base','R@100'):
        rows=[];replays=[];fits=[]
        for f in (0,1):
            meta=json.loads((HERE/f'fit_{state}_{f}.json').read_text())
            fits.append(meta)
            assert meta['verified_relative_residual']<.02
        assert set(x['prompt_hash'] for x in fits[0]['questions']).isdisjoint(x['prompt_hash'] for x in fits[1]['questions'])
        for b in range(1,6):
            fit=b%2
            v=torch.load(CACHE/f'axis_{state}_{fit}.pt',mmap=True,weights_only=True)
            grad=torch.load(CACHE/f'grad_{state}_{b}.pt',mmap=True,weights_only=True)
            meta=json.loads((HERE/f'replay_{state}_{b}.json').read_text())
            assert grad.shape==(len(ARMS),v.numel())
            coeff=np.zeros(len(ARMS))
            for j in range(0,v.numel(),200000):
                sl=slice(j,j+200000)
                coeff+=(grad[:,sl].double()@v[sl].double()).numpy()
            gram=np.array(meta['gram'])
            delta=np.array([1.,-1.,-1.,0.,0.])
            err=math.sqrt(max(delta@gram@delta,0)/gram[0,0])
            assert err<.02
            meta.update(additivity_relative_error=err)
            replays.append(meta)
            rows.append(summarize(gram,coeff))
        axes=[torch.load(CACHE/f'axis_{state}_{f}.pt',mmap=True,weights_only=True) for f in (0,1)]
        axis_cos=sum(torch.dot(a.double(),b.double()).item() for a,b in zip(axes[0].split(200000),axes[1].split(200000)))
        results['states'][state]=dict(fit_axis_absolute_cosine=abs(axis_cos),per_batch=rows,
                by_test_fold=[pool(rows[0::2]),pool(rows[1::2])],all=pool(rows),fits=fits,replays=replays)
    write(HERE/'results.json',results)
    for state,data in results['states'].items():
        print(state,[(k,round(100*v['coverage'],3)) for k,v in data['all'].items()])


if __name__=='__main__':
    main()

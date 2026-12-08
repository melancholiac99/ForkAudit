"""Independent streamed Gram of exported named slices, including fold recombination."""
import argparse
import json
import numpy as np
import torch
from packets import HERE, STORE

def main(arm):
    labels=('A0','A1',arm+'0',arm+'1')
    torch.set_num_threads(4)
    gram=torch.zeros((4,4),dtype=torch.float64)
    for rank in range(4):
        parts=[torch.load(STORE/f'{a}-rank{rank}.pt',mmap=True,map_location='cpu') for a in labels]
        for k,(shape,start,v) in parts[0].items():
            assert all(p[k][:2]==(shape,start) for p in parts)
            for j in range(0,len(v),262144):
                block=torch.stack([p[k][2][j:j+262144] for p in parts]).double()
                gram+=block@block.T
    g=gram.numpy()
    history=json.loads((HERE.parents[1]/'functional_only/cross_prompt_gradient/results.json').read_text())
    eyes=np.eye(4)
    vectors={}
    for i in (0,1):
        f,a=eyes[2+i],eyes[1-i]
        c=(f@g@a)/(a@g@a)
        for name,v in [(arm,f),('parallel',c*a),('perp',f-c*a),('A',eyes[i])]:
            vectors[f'{name}{i}']=v
        if arm in ('F','R'): assert abs(f@g@a/((f@g@f)*(a@g@a))**.5-history['folds'][i]['cosine_to_heldout_axis'][arm])<.002
        assert abs(a@g@(f-c*a))<1e-10
    for label in (arm,'parallel','perp','A'):
        vectors[label]=vectors[label+'0']+vectors[label+'1']
    stats={k:{'coeff':v.tolist(),'norm':float((v@g@v)**.5)} for k,v in vectors.items()}
    actual={r['label']:r['norm'] for r in map(json.loads,(STORE/'native.jsonl').read_text().splitlines())}
    if arm!='F': actual.update({r['label']:r['norm'] for r in map(json.loads,(STORE/'extra_native.jsonl').read_text().splitlines())})
    for k in labels:
        assert abs(stats[k]['norm']/actual[k]-1)<1e-5
    err=abs(stats['A']['norm']/actual['A']-1)
    assert err<.005
    (HERE/('geometry.json' if arm=='F' else f'geometry_{arm}.json')).write_text(json.dumps(dict(labels=labels,gram=g.tolist(),vectors=stats,
        recombined_A_relative_norm_error=err,native=actual),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',nargs='?',default='F',choices=['F','C','G','R']);main(p.parse_args().arm)

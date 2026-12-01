"""Recover the exact historical B mask with the original eight-position LM-head batches."""
from pathlib import Path
import json
import numpy as np
import torch
from probe import HERE,frozen
from run_supplement import WORK

@torch.inference_mode()
def run():
    head=frozen.load(frozen.CACHE/'head.pt').cuda()
    changed=[]
    for lane in range(4):
        manifest=json.loads((HERE/f'inputs-{lane}.json').read_text())
        data=np.load(HERE/f'tokens-{lane}.npz')['values']
        data=data[data[:,0]==0]
        hist=np.load(HERE.parent/f'orthogonality_probe/positions-{lane}.npz')
        for idx in manifest['reference']['questions'][lane::4]:
            h=frozen.load(frozen.CACHE/f'features-{idx}.pt')['h'].cuda()
            teacher=frozen.load(frozen.ROOT/f'run/internalization-v1/teacher/{idx}.pt').cuda()
            entries=[]
            for j in range(0,len(h),8):
                def lp(x):return (torch.nn.functional.linear(x[j:j+8],head).double()/1.1).log_softmax(-1)
                lq,ls=lp(teacher),lp(h)
                loc,tok=(lq.exp()*(lq-ls)>.05).nonzero(as_tuple=True)
                entries.extend(zip((loc+j).tolist(),tok.tolist()))
            original=hist['values'][hist['question']==idx,0,0,0]
            assert np.array_equal(np.bincount([i for i,t in entries],minlength=len(h)),original)
            previous=data[data[:,1]==idx,2:4].astype(int)
            if set(map(tuple,previous))!=set(entries):
                np.save(WORK/f'fixed-{idx}.npy',np.array(entries,dtype=np.int32))
                changed.append(idx)
    (WORK/'changed.json').write_text(json.dumps(changed))
    print('changed',len(changed),changed,flush=True)
if __name__=='__main__':run()

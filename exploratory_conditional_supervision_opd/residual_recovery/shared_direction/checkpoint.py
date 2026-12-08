"""Score existing C/G/R checkpoints on fixed pairs; check the earlier 2048-state forward."""
import argparse
import hashlib
import json
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from packets import HERE,MODELS,prepare


@torch.inference_mode()
def score(arm):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    path=MODELS[arm]
    manifest=json.loads((HERE.parent/'manifest.json').read_text())['checkpoints'][arm]
    for name,digest in manifest['weights'].items():
        h=hashlib.sha256()
        with (path/name).open('rb') as f:
            for chunk in iter(lambda:f.read(8<<20),b''): h.update(chunk)
        assert digest==h.hexdigest()
    model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32,attn_implementation='sdpa').cuda().eval()
    packets,state=prepare()
    pairs=np.full((len(state),16),np.nan,np.float32)
    original=np.load(HERE.parent/f'{arm}.npz')['fp32'].reshape(-1,16)
    maxerr=0.
    for kind,ix,seq,rows,ids,_ in packets:
        h=model.model(torch.tensor(seq,device='cuda')[None],use_cache=False)[0][0,torch.tensor(rows,device='cuda')]
        z=torch.cat([(hs@model.lm_head.weight.T).gather(1,t) for hs,t in
                     zip(h.split(64),torch.tensor(ids,device='cuda').long().split(64),strict=True)]).cpu().numpy()
        if kind=='pairs':
            pairs[ix]=z
        else:
            maxerr=max(maxerr,float(np.max(abs(z-original[ix]))))
    assert np.isfinite(pairs).all() and maxerr<.01,maxerr
    np.savez_compressed(HERE/f'checkpoint_{arm}.npz',state=state,pairs=pairs,probe_max_abs_diff=maxerr)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=('C','G','R'));score(p.parse_args().arm)

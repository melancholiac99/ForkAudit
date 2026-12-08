"""Extract full-vocabulary OTHER for the matched positions without subtraction."""
import argparse
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from packets import HERE,HIGH,MODELS,prepare
import sys
sys.path.insert(0,str(HERE.parents[1]))
from objective import events


@torch.inference_mode()
def main(arm):
    torch.set_float32_matmul_precision('highest')
    packets,state=prepare()
    model=AutoModelForCausalLM.from_pretrained(MODELS[arm],dtype=torch.float32,attn_implementation='sdpa').cuda().eval()
    out=np.full((len(state),17),np.nan)
    for kind,ix,seq,rows,ids,_ in packets:
        if kind!='pairs':continue
        h=model.model(torch.tensor(seq,device='cuda')[None],use_cache=False)[0][0,torch.tensor(rows,device='cuda')]
        out[ix]=torch.cat([events(hs@model.lm_head.weight.T,inds) for hs,inds in
                           zip(h.split(32),torch.tensor(ids,device='cuda').long().split(32),strict=True)]).cpu().numpy()
    assert np.isfinite(out).all()
    np.testing.assert_allclose(np.exp(out).sum(1),1,atol=1e-12)
    np.savez_compressed(HERE/f'events_{arm}.npz',state=state,lp=out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=('Base','Teacher'));main(p.parse_args().arm)

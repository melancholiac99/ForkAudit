"""Check every deployed final evaluation weight against rounding the archived master."""
import json
from pathlib import Path
import sys
import torch
from safetensors import safe_open

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'block_transfer'))
from snapshot import snapshots, ROOT


def main():
    torch.set_num_threads(2)
    graft=snapshots(50,'cpu')[0]
    count=tensors=mismatch=0
    for p in sorted((ROOT/'export').glob('*.safetensors')):
        with safe_open(str(p),framework='pt',device='cpu') as f:
            for n in f.keys():
                observed=f.get_tensor(n)
                assert observed.dtype==torch.bfloat16
                master=graft.get_parameter(n)
                assert master.shape==observed.shape
                for a,b in zip(master.reshape(-1).split(1<<20),observed.reshape(-1).split(1<<20),strict=True):
                    mismatch+=int((a.bfloat16()!=b).sum())
                    count+=a.numel()
                tensors+=1
    assert tensors==len(graft.shapes)
    (HERE/'export.json').write_text(json.dumps(dict(tensors=tensors,coordinates=count,mismatches=mismatch),indent=2)+'\n')


if __name__=='__main__':
    main()

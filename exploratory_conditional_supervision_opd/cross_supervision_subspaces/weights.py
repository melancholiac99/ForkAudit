"""Load one named matrix at a time, retaining native FSDP precision."""
import json
from pathlib import Path
from safetensors import safe_open
import torch

HERE=Path(__file__).resolve().parent
VOL=Path('/mnt/data3/ForkAudit/fork-branched-opd')
CACHE=Path('/mnt/data5/ForkAudit/cross-supervision-subspaces')
CACHE.mkdir(exist_ok=True)
BASE=VOL/'selfrl-opd/student'
RAW={'A':VOL/'short-prefix-opd/baseline-2048','C':VOL/'conditional-supervision/C/formal',
     'G':VOL/'conditional-mechanism/G/formal'}
HF={'B':BASE,'F':VOL.parent/'functional-only-export50','R':VOL/'a-minus-beta/export50'}


class Weights:
    def __init__(self, labels):
        self.raw={};self.files={};self.paths=set()
        for tag in labels:
            if tag in HF:
                f={}
                for path in sorted(HF[tag].glob('*.safetensors')):
                    self.paths.add(path)
                    with safe_open(str(path),framework='pt') as h:
                        for k in h.keys():
                            assert k not in f
                            f[k]=path
                self.files[tag]=f
            else:
                stage=25 if tag.endswith('25') else 50
                folder=RAW[tag[0]]/f'checkpoints/global_step_{stage}/actor'
                paths=[folder/f'model_world_size_4_rank_{i}.pt' for i in range(4)]
                self.paths.update(paths)
                self.raw[tag]=[torch.load(p,mmap=True,map_location='cpu',weights_only=False) for p in paths]
    def get(self,tag,key):
        if tag in HF:
            with safe_open(str(self.files[tag][key]),framework='pt') as h:
                return h.get_tensor(key)
        shards=[s[key] for s in self.raw[tag]]
        assert all(x.placements[0].is_shard(dim=0) and x.dtype==torch.float32 for x in shards)
        return torch.cat([x.to_local() for x in shards])

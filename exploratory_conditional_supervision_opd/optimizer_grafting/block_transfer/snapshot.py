"""Materialize checksum-verified tensor views on the dedicated data disk."""
from pathlib import Path
import sys, os, json
import torch
from safetensors import safe_open

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'training'))
from restore import restore,BASE
from train import ROOT
WORK=Path('/mnt/data5/ForkAudit/block-transfer')
FIELDS=('graft','old','adam','mom','var')

class DiskSnapshot:
    def __init__(self, folder, field, shapes):
        self.folder, self.field, self.shapes = folder, field, shapes
    def get_parameter(self,name):
        shape=self.shapes[name]
        return torch.from_file(str(self.folder/f'{self.field}-{name}.bin'),shared=True,
                               size=shape.numel(),dtype=torch.float32).view(shape)

def snapshots(step,device):
    folder=WORK/str(step)
    folder.mkdir(parents=True,exist_ok=True)
    with safe_open(str(BASE/'model.safetensors'),framework='pt') as f:
        shapes={n:torch.Size(f.get_slice(n).get_shape()) for n in f.keys()}
    objects=[DiskSnapshot(folder,k,shapes) for k in FIELDS]
    done=folder/'verified.json'
    if not done.exists():
        assert device=="cuda", "Snapshot recovery requires native CUDA arithmetic"
        torch.cuda.set_per_process_memory_fraction(0.009)
        restore(ROOT/'formal/snapshots'/str(step),0,objects)
        tmp=done.with_suffix('.partial')
        tmp.write_text(json.dumps({'step':step,'device':device,'fields':FIELDS}))
        tmp.replace(done)
    for field in FIELDS:
        for n,s in shapes.items():
            assert (folder/f'{field}-{n}.bin').stat().st_size==4*s.numel()
    return objects

if __name__=='__main__':
    torch.set_num_threads(2)
    snapshots(int(sys.argv[1]),sys.argv[2])

"""Copy trained models and frozen replay inputs onto the attached data volume."""
import argparse
from pathlib import Path
import shutil

from frozen_data import BASE_CAPTURE,SCORES
from runtime_common import HERE,ROOT,save,sha
import json


def verified_copy(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    src_sum=sha(src)
    if not dest.exists():
        tmp=dest.with_suffix(dest.suffix+'.partial')
        shutil.copy2(src,tmp)
        assert sha(tmp)==src_sum, tmp
        tmp.replace(dest)
    else:
        assert sha(dest)==src_sum, dest
    return dict(bytes=src.stat().st_size,sha256=src_sum)


def main(dest, final):
    sources={}
    for arm in ('Direct-1','Functional-1'):
        receipt=json.loads((ROOT/arm/'verified.json').read_text())
        ckpt=Path(receipt['checkpoints'])
        for path in ckpt.rglob('*'):
            if path.is_file():
                sources[Path('checkpoints')/arm/path.relative_to(ckpt)]=path
        export=Path('/run/sparse-opd-exports')/arm
        for path in export.iterdir():
            if path.is_file():
                sources[Path('export')/arm/path.name]=path
    sources[Path('frozen/A25/batch.pt')]=ROOT/'capture-A25/batch.pt'
    sources[Path('frozen/base/batch.pt')]=BASE_CAPTURE/'batch.pt'
    sources[Path('frozen/base/diagnostic_input.pt')]=SCORES
    if final:
        for path in (ROOT/'evaluation').rglob('*'):
            if path.is_file():
                sources[path.relative_to(ROOT)]=path
        for path in (ROOT/'panel').glob('*.npz'):
            sources[path.relative_to(ROOT)]=path
    manifest={str(rel):verified_copy(src,dest/rel) for rel,src in sources.items()}
    name='storage_final.json' if final else 'storage_models.json'
    save(dest/name,manifest)
    save(HERE/name,dict(directory=str(dest),files=manifest,total_bytes=sum(v['bytes'] for v in manifest.values())))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--final',action='store_true')
    args=p.parse_args()
    main(args.dest,args.final)

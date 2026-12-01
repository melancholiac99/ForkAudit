"""Exact results obtainable from the frozen r_finite_probe row archives alone."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent/'r_finite_probe'


def run():
    manifest = json.loads((ORIGINAL/'results.json').read_text())['raw_sha256']
    result = {}
    hist = np.zeros((3, 5), dtype=np.int64)
    group = np.zeros((3, 2), dtype=np.float64)
    tasks = set()
    for name, digest in sorted(manifest.items()):
        path = ORIGINAL/'raw'/name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        with np.load(path) as z:
            tasks.update(np.unique(z['task']).tolist())
            for i,k in enumerate((0,100,200)):
                n = z[f'n{k}']
                hist[i] += np.bincount(np.minimum(n,4), minlength=5)
                if k:
                    group[i] += [2*z[f'cR{k}'][mask].sum() for mask in (n>0,n>=2)]
    for i,k in enumerate((0,100,200)):
        h=hist[i]
        assert h.sum()==1185192 and len(tasks)==1500
        result[str(k)] = dict(count_0_1_2_3_ge4=h.tolist(), fractions=(h/h.sum()).tolist(),
            singleton_given_nonempty=h[1]/h[1:].sum(), multi_fraction=h[2:].sum()/h.sum(),
            group_L1_nonempty_and_multi=group[i].tolist() if k else None)
    (HERE/'archived.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    run()

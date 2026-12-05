import hashlib,json
from pathlib import Path
import numpy as np
import torch
from feedback import features,feedback

ROOT=Path('/run/selfrl').resolve().parent/'conditional-feedback'
HERE=Path(__file__).resolve().parent

def main():
    cal,diag=[torch.load(ROOT/(n+'.pt'),weights_only=True) for n in ('calibration','diagnostic')]
    assert not {r['qid'] for r in cal}&{r['qid'] for r in diag}
    x=features(torch.cat([r['s'] for r in cal]))[0].numpy()
    edges=np.quantile(x,[.25,.5,.75],axis=0)
    (HERE/'edges.json').write_text(json.dumps(dict(cuts=edges.tolist(),rows=len(x),source_questions=[r['qid'] for r in cal]),indent=2))
    s,t=[torch.cat([r[k] for r in diag]) for k in ('s','t')]
    q=np.concatenate([np.repeat(r['qid'],len(r['s'])) for r in diag])
    _,weights=features(s)
    results={}
    for arm in ('A','B','C'):
        out,report,donors=feedback(s,t,q,edges,1,arm,True)
        if arm=='A':torch.testing.assert_close(out,(t-s)*weights)
        if arm=='B':torch.testing.assert_close(out,(t-s)[donors]*weights)
        results[arm]=report
    results['inputs']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [ROOT/'calibration.pt',ROOT/'diagnostic.pt']}
    (HERE/'frozen_results.json').write_text(json.dumps(results,indent=2)+'\n')
    print({k:results[k]['M'] for k in 'ABC'})

if __name__=='__main__':main()

"""Verify exports and replay the historical BF16 margins on the archived probe."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from score import HERE, VOL, MODELS, PROBE_SHA


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    manifests = {a:VOL/path/'formal/export.json' for a,path in {
        'R':'a-minus-beta','M':'mu-only','C':'conditional-supervision/C',
        'F':'functional-only','G':'conditional-mechanism/G'}.items()}
    exports = {}
    for arm, folder in MODELS.items():
        hashes = {p.name:sha(p) for p in sorted(folder.glob('*.safetensors'))}
        assert hashes
        matched = None
        if arm in manifests:
            ref = json.loads(manifests[arm].read_text())
            matched = {k:hashes.get(k)==v for k,v in ref.items() if k.endswith('.safetensors')}
        exports[arm] = dict(source=str(folder),weights=hashes, historical_digest_match=matched,
                            scores_sha256=sha(HERE/f'{arm}.npz'))
    historical=json.loads((HERE.parent/'a_minus_beta/probe.json').read_text())['results']
    scores={arm:torch.tensor(np.load(HERE/f'{arm}.npz')['bf16']).double().reshape(-1,16)
            for arm in ('Base','Teacher','A','F','R')}
    top=scores['Teacher'].argmax(-1)
    other=torch.where(top==0,1,0)
    pos=torch.arange(len(top))
    checks={}
    for group,mask in [('agree',top==0),('conflict',top!=0)]:
        assert int(mask.sum())==historical[group]['positions']
        def values(z):
            lp=z.log_softmax(-1)
            return torch.stack((z[pos,top]-z[pos,other],-(lp.exp()*lp).sum(-1)),dim=1)[mask]
        for arm in ('A','F','R'):
            delta=values(scores[arm])-values(scores['Base'])
            for i,metric in enumerate(['margin_change','entropy_change']):
                checks[f'{group}_{arm}_{metric}']=abs(float(delta[:,i].mean())-historical[group][arm][metric]['mean'])
    manifest=dict(probe_sha256=PROBE_SHA,torch=str(torch.__version__),transformers=transformers.__version__,
                  device=torch.cuda.get_device_name(0),checkpoints=exports,historical_BF16_absolute_difference=checks)
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Maximum historical probe readout difference:',max(checks.values()))
    print('Weight receipts:',{a:x['historical_digest_match'] for a,x in exports.items()})


if __name__=='__main__':
    main()

import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
out = {}
lines = ['# Crossed output-head interventions', '',
         'Each pair shares the same frozen student and the same full-vocabulary Grafting KL. Intervals pair-resample the 32 questions with local KL recalibration. Cross-stage transplants keep the parameter coordinates fixed.', '',
         '|Step|Panel|Difference|Finite gain difference [95% interval]|Zero-dose slope / Fisher RMS, difference|',
         '|---|---|---|---|---|']
for n in (1,26):
    native, cross = (json.loads((root/f'{kind}{n}.json').read_text()) for kind in ('step','cross'))
    for panel, data in native.items():
        assert data['qids']==cross[panel]['qids']
        arms = data['arms'] | cross[panel]['arms']
        values = {}
        for name,arm in arms.items():
            obs=np.array(arm['observations'])
            target=np.array(arms['moment']['observations'])[:,1]
            gain,kl,slope,dk=obs.T
            assert abs(kl.mean()-target.mean())<=max(1e-13,1.01e-6*target.mean())
            shift=(target-kl)*slope.mean()/dk.mean()
            local,fisher=np.mean(arm['local'],axis=0)
            values[name]=(gain+shift-shift.mean(),local/np.sqrt(fisher))
        samples=np.random.default_rng(42).integers(0,len(target),(10000,len(target)))
        def record(label,a,b):
            delta=a[0]-b[0]
            lo,hi=np.quantile(delta[samples].mean(1),[.025,.975])
            v=[delta.mean(),lo,hi,a[1]-b[1]]
            out[f'{n}_{panel}_{label}']=v
            lines.append(f'|{n}|{panel}|{label}|{v[0]:+.8f} [{lo:+.8f}, {hi:+.8f}]|{v[3]:+.6f}|')
            return delta,v[3]
        f=record('full - moment',values['full'],values['moment'])
        record('swapped Gram - native Gram',values['swap'],values['full'])
        record('transplant full - transplant raw',values['transplant_full'],values['transplant'])
        if n==26:
            g=record('current full - current raw',values['current_full'],values['current'])
            record('current full - moment full',values['current_full'],values['full'])
            record('geometry by drive interaction',g,f)
lines+=['','Both panels show a strong positive interaction between using the current gradient and using Full Gram at step 26. This intervention changes the drive while holding the input Gram, model, questions and policy KL fixed. Full Gram on the fresh gradient also beats Full Gram on the optimizer moment. Swapping in the Base Gram while keeping the step-26 moment does not recover the Base-sized gain. Positive geometry gain on the transplanted Base drive still leaves its absolute step-26 gain negative. All comparisons are post-hoc and share a single Grafting trajectory. They do not establish a Full Gram own-trajectory slowdown or recommend deleting momentum in training.']
(root/'REPORT.md').write_text('\n'.join(lines)+'\n')
(root/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

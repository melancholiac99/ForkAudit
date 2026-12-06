from run import D, DEPTHS, GROUPS, ROOT, SEED, X, model, save
import json
import os
from pathlib import Path

import numpy as np
import torch

CACHE = Path(os.environ.get('SHIFT_CACHE', '/mnt/data3/ForkAudit/independent-shift-cache'))
CACHE.mkdir(exist_ok=True, parents=True)


def logits(models, seqs, positions):
    n = max(map(len, seqs))
    ids = torch.tensor([s+[0]*(n-len(s)) for s in seqs], device='cuda')
    rows = [i for i, ps in enumerate(positions) for _ in ps]
    cols = [j for ps in positions for j in ps]
    return [m.lm_head(m.model(ids, use_cache=False).last_hidden_state[rows,cols]).float() for m in models]


def kl(a, b):
    x = a.double().log_softmax(-1)
    return (x.exp()*(x-b.double().log_softmax(-1))).sum(-1)


def artificial(models):
    names = sum((X['groups'][g] for g in ('Math','Simple','Code','WildChat')), [])
    seqs = [X['prompts'][n]['ids']+h['ids'] for n in names for h in X['prefixes'].values()]
    seqs.sort(key=len)
    total = 0
    for i in range(0,len(seqs),8):
        batch = seqs[i:i+8]
        a,b = logits(models,batch,[[len(s)-1] for s in batch])
        total += (b-a).double().sum(0)
    mean = total/len(seqs)
    torch.save((mean-mean.mean()).cpu(),CACHE/'manual.pt')


@torch.inference_mode()
def main(group):
    ms = [model(m) for m in ('student','teacher')]
    if group == 'manual':
        artificial(ms)
        return
    data = json.loads((D/(group+'.json')).read_text())
    results = []
    bank = {}
    targets = {}
    for row in data:
        y,p = row['ids'],row['prompt_ids']
        depths = [d for d in DEPTHS if d <= len(y)-(row['finish']=='eos')]
        if not depths:
            continue
        z,t = logits(ms,[p+y[:depths[-1]]],[[len(p)+d-1 for d in depths]])
        diff = (t-z).double()
        bank[row['i']] = (diff-diff.mean(-1,keepdim=True)).mean(0).cpu()
        if group == 'Self':
            targets[row['i']] = (depths,z.cpu(),t.cpu())
        lp,lq = z.double().log_softmax(-1),t.double().log_softmax(-1)
        lr = lq-lp
        # Stable T0 ranking by descending logit, token ID breaks ties.
        ids = z.argsort(dim=-1,descending=True,stable=True)[:,:16]
        cand = t.gather(-1,ids)
        inversion = (cand[:,1:]>cand[:,:-1]).any(-1)
        for j,d in enumerate(depths):
            results.append(dict(i=row['i'],name=row['name'],depth=d,
                fkl=kl(t[j],z[j]).item(),rkl=kl(z[j],t[j]).item(),
                sampled_id=y[d] if d<len(y) else None,
                sampled_lr=lr[j,y[d]].item() if d<len(y) else None,
                ids=ids[j].tolist(),delta=lr[j,ids[j]].tolist(),rerank=bool(inversion[j])))
    torch.save(bank,CACHE/(group+'.pt'))
    if targets:
        torch.save(targets,CACHE/'targets.pt')
    save('states_'+group+'.json',results)


if __name__ == '__main__':
    import sys
    main(sys.argv[1])

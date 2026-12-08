"""Build the cross-question scalar on the whole batch before worker splitting."""
from collections import defaultdict
import numpy as np
import torch


def matching(ids, logp, prompt, seed):
    cols = np.argsort(-logp, axis=1, kind='stable')[:, :2]
    groups = defaultdict(list)
    for row in np.flatnonzero(logp[np.arange(len(ids)),cols[:,1]] >= np.log(.05)):
        i,j = sorted(cols[row],key=lambda c: ids[row,c])
        groups[(int(ids[row,i]),int(ids[row,j]))].append((row,i,j))
    rng = np.random.default_rng(seed)
    pairs = []
    for identity in sorted(groups):
        remaining = groups[identity]
        rng.shuffle(remaining)
        remaining.reverse()
        while remaining:
            first = remaining.pop()
            j = next((k for k in range(len(remaining)-1,-1,-1)
                      if prompt[remaining[k][0]] != prompt[first[0]]),None)
            if j is None:
                break
            pairs.append((first,remaining.pop(j)))
    return np.asarray(pairs,dtype=np.int64).reshape(-1,2,3)


@torch.no_grad()
def apply(batch, step, arm):
    d = batch.batch
    mask = d['response_mask'].bool()
    lp = d['student_top_k_log_probs'][mask].float()
    ids = d['student_top_k_ids'][mask]
    p = d['input_ids'][:,:-mask.shape[1]]
    att = d['attention_mask'][:,:-mask.shape[1]].bool()
    prompts = [tuple(x[m].tolist()) for x,m in zip(p,att)]
    labels = {key:i for i,key in enumerate(prompts)}
    prompt = np.repeat([labels[k] for k in prompts],mask.sum(1).cpu().numpy())
    pairs = matching(ids.cpu().numpy(),lp.cpu().numpy(),prompt,42000+step)
    if not len(pairs):
        raise ValueError('No cross-question pairs in complete batch')
    row,i,j = torch.as_tensor(pairs,device=lp.device).unbind(-1)
    # The scorer retains the historical full-head cost. Only matched contrasts enter the actor.
    lq = d['teacher_on_student_log_probs'][mask].float()
    delta = (lq[row,i]-lq[row,j])-(lp[row,i]-lp[row,j])
    mean = delta.mean(1,keepdim=True)
    if arm == 'Mean':
        value = mean.expand_as(delta)
    elif arm == 'Difference':
        value = delta-mean
    else:
        raise ValueError(arm)
    result = torch.zeros_like(lp)
    result[row,i] = value
    result[row,j] = -value
    assert torch.isfinite(result).all()
    full = torch.zeros_like(d['student_top_k_log_probs'])
    full[mask] = result.to(full)
    return full, {'margin/pairs':len(pairs),'margin/positions':len(lp),
                  'margin/scalar_rms':value.square().mean().sqrt().item()}

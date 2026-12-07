"""Equal-position, concatenated-vector cosines on verified native actor feedback."""
import json
from pathlib import Path

import torch

from functional import components
from historical import attach


def compare(batch, original, directory):
    attach(batch, original, directory)
    valid = batch.batch['response_mask'].bool()
    lp = batch.batch['student_top_k_log_probs'][valid].double()
    a = original[valid]
    mass, entropy, residual = components(lp, a)
    f = (mass + entropy).to(a).double()
    r = (a.double() - entropy).to(a).double()
    tail = batch.batch['tail_l2'][valid].double().unsqueeze(-1)

    def grad(adv):
        mu = adv.sum(-1, keepdim=True)
        return torch.cat((adv - lp.exp()*mu, -tail*mu), dim=-1)

    def comparisons(a, f, r):
        # All positions concatenated in candidate coordinates; never mix token IDs across rows.
        rows = {}
        for name, x, y in [('F-R',f,r), ('F-A',f,a), ('R-A',r,a)]:
            dot = (x*y).sum()
            rows[name] = (dot/(x.norm()*y.norm())).item()
        return rows

    data = dict(positions=int(valid.sum()), advantage=comparisons(a.double(),f,r),
                relative=comparisons(entropy+residual,entropy,residual),
                logit=comparisons(grad(a.double()),grad(f),grad(r)))
    Path(directory,'local.json').write_text(json.dumps(data,indent=2,allow_nan=False))

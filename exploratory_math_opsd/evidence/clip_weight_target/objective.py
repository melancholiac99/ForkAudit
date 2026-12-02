import torch

T = 1.1
ARMS = ('R-WeightOnly', 'R-TargetOnly')
CORNERS = ('Noclip', *ARMS, 'R')


def objective(student, teacher, arm, monitor=False):
    dtype = torch.float64 if student.dtype == torch.float64 else torch.float32
    lp = (student.to(dtype) / T).log_softmax(-1)
    with torch.no_grad():
        lq = (teacher.detach().to(dtype) / T).log_softmax(-1)
        q = lq.exp()
        terms = q * (lq - lp.detach())
        mask = terms > .05
        retained = lq.masked_fill(mask, -torch.inf)
        log_mass = retained.logsumexp(-1, keepdim=True)
        # Nonfinite inputs/empty complements propagate to the numerical check.
        log_mass = torch.where(mask.any(-1, keepdim=True), log_mass, torch.zeros_like(log_mass))
        mass = log_mass.exp()
        conditional = (retained-log_mass).exp()
    if arm in ('Noclip', 'R-WeightOnly'):
        loss = (q * (lq-lp)).sum(-1)
    elif arm in ('R', 'R-TargetOnly'):
        loss = (conditional * ((retained-log_mass).masked_fill(mask, 0.)-lp)).sum(-1)
    else:
        raise ValueError(arm)
    if arm in ('R-WeightOnly','R'):
        loss = loss * mass.squeeze(-1)
    if not monitor:
        return loss
    with torch.no_grad():
        p = lp.detach().exp()
        full = q-p
        target = conditional-p
        values = [mask.sum(-1),mass.flatten(),terms.sum(-1),-(p*lp.detach()).sum(-1),
                  (lp.argmax(-1)==lq.argmax(-1)).float()]
        for g in (full,target):
            values.extend((g.abs().sum(-1),g.norm(dim=-1)))
        return loss,torch.stack(values,dim=1)

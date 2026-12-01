"""Exact logit-space objectives, summed over supervised positions."""
import torch

T = 1.1
NAMES = ('entropy','teacher_forward_kl','teacher_reverse_kl','base_forward_kl','top1','student_mass32','teacher_mass32','stop_probability')


def loss_rows(s,t,arm):
    if arm=='OPD-RKL32':
        ids=s.detach().topk(32).indices
        lp=(s.gather(-1,ids)/T).log_softmax(-1)
        lq=(t.detach().gather(-1,ids)/T).log_softmax(-1)
        return (lp.exp()*(lp-lq)).sum(-1)
    assert arm=='OPD-FKL'
    lp=(s/T).log_softmax(-1)
    lq=(t.detach()/T).log_softmax(-1)
    return (lq.exp()*(lq-lp)).sum(-1)


@torch.no_grad()
def metrics(s,t,b,eos):
    lp,lq,lb=[(x.float()/T).log_softmax(-1) for x in (s,t,b)]
    p,q=lp.exp(),lq.exp()
    ids=s.topk(32).indices
    return torch.stack([-(p*lp).sum(),(q*(lq-lp)).sum(),(p*(lp-lq)).sum(),
                        (lb.exp()*(lb-lp)).sum(),(s.argmax(-1)==t.argmax(-1)).sum(),
                        p.gather(-1,ids).sum(),q.gather(-1,ids).sum(),p[:,eos].sum()])

TAU = 4.0
GAMMA = 0.25


@torch.no_grad()
def regret(teacher_logits, tokens):
    logits = teacher_logits.float()
    chosen = logits.gather(1, tokens[:, None]).squeeze(1)
    values = (logits.amax(-1) - chosen) / T
    assert torch.isfinite(values).all() and (values >= 0).all()
    return values


@torch.no_grad()
def prefix_weights(values, lengths):
    weights = []
    for sequence in values.split(lengths):
        assert len(sequence)
        excess = (sequence[:-1] - TAU).clamp_min(0)
        prior = torch.cat((sequence.new_zeros(1), excess.cumsum(0)))
        weights.append((-GAMMA * prior).exp())
    return torch.cat(weights)


def weighted_rows(loss_values, weights):
    return loss_values * weights.detach()

"""Detached single-query objectives. The only teacher input is one score per row."""
import torch

ARMS = ('Direct-1', 'Functional-1')


def draw(student, seed):
    if student.ndim != 2 or student.shape[1] != 16 or not student.isfinite().all():
        raise ValueError('Expected finite valid Top-16 student rows')
    rng = torch.Generator(device=student.device).manual_seed(seed)
    return torch.multinomial(student.detach().double().softmax(-1), 1, generator=rng)


def basis(student):
    lp = student.double().log_softmax(-1)
    w = lp.exp()
    h = -w * (lp - (w * lp).sum(-1, keepdim=True))
    h -= h.mean(-1, keepdim=True)
    norm = h.norm(dim=-1, keepdim=True)
    return w, h / torch.where(norm > 0, norm, 1.)


@torch.no_grad()
def signal(student, rank, feedback, arm):
    if (student.ndim != 2 or student.shape[-1] != 16 or
            rank.shape != student[:, :1].shape or feedback.shape != rank.shape):
        raise ValueError('Expected exactly one rank and teacher feedback scalar per position')
    if arm == 'Direct-1':
        return torch.zeros_like(student).scatter_(1, rank, feedback.to(student))
    if arm != 'Functional-1':
        raise ValueError(arm)
    w, e = basis(student)
    beta = feedback * (e.gather(1, rank) - (w * e).sum(1, keepdim=True))
    return (feedback * w + beta * e).to(student)

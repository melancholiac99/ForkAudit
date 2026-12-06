"""Compressed supervision in the native student-candidate event space."""
import torch


def events(logits, ids):
    z = logits.double()
    outside = z.scatter(-1, ids, -torch.inf).logsumexp(-1, keepdim=True)
    return torch.cat((z.gather(-1, ids), outside), -1).log_softmax(-1)


def uniform_head(lp):
    head = lp[:, :-1].logsumexp(-1, keepdim=True) - lp.new_tensor(16.).log()
    return torch.cat((head.expand(-1, 16), lp[:, -1:]), -1)


def basis_rows(table, ids, k):
    rows = table[:k].T[ids].double()
    return torch.cat((rows, torch.zeros_like(rows[:, :1])), 1)


def moments(rows, lq):
    return (rows * lq.exp().unsqueeze(-1)).sum(1)


@torch.no_grad()
def reconstruct(lp, rows, m):
    # Whiten column geometry without using the target distribution.
    b, r = torch.linalg.qr(rows, mode='reduced')
    target = torch.linalg.solve_triangular(r.mT, m.unsqueeze(-1), upper=False).squeeze(-1)
    c = torch.zeros_like(target)
    eye = torch.eye(c.shape[1], dtype=c.dtype, device=c.device)
    iterations = torch.zeros(len(c), dtype=torch.long, device=c.device)
    pending = torch.arange(len(c),device=c.device)
    for _ in range(100):
        mat, coeff, prior, goal = b[pending], c[pending], lp[pending], target[pending]
        logits = prior + (mat @ coeff.unsqueeze(-1)).squeeze(-1)
        prob = logits.softmax(-1)
        mu = (mat * prob.unsqueeze(-1)).sum(1)
        grad = mu - goal
        active = grad.abs().amax(-1) > 2e-13
        pending = pending[active]
        if not len(pending):
            break
        mat, coeff, prior, goal = mat[active], coeff[active], prior[active], goal[active]
        prob, mu, grad = prob[active], mu[active], grad[active]
        centered = mat - mu[:, None]
        h = centered.mT @ (centered * prob.unsqueeze(-1))
        # Damping conditions the Newton direction only; the dual is unmodified.
        direction = torch.linalg.solve(h + 1e-14 * eye, grad.unsqueeze(-1)).squeeze(-1)
        descent = (grad * direction).sum(-1)
        scale = torch.ones_like(descent)
        old = logits[active].logsumexp(-1) - (goal*coeff).sum(-1)
        shift = (mat @ direction.unsqueeze(-1)).squeeze(-1)
        natural = logits[active]
        for _ in range(60):
            trial = coeff - scale[:, None]*direction
            value = (natural - scale[:,None]*shift).logsumexp(-1) - (goal*trial).sum(-1)
            reject = value > old - 1e-4*scale*descent + 2e-15*(1+old.abs())
            if not reject.any():
                break
            scale = torch.where(reject, scale*.5, scale)
        c[pending] = trial
        iterations[pending] += 1
    result = (lp + (b @ c.unsqueeze(-1)).squeeze(-1)).log_softmax(-1)
    residual = ((b*result.exp().unsqueeze(-1)).sum(1)-target).abs().amax(-1)
    return result, residual, iterations


def head_reconstruction(lp, teacher_head, log_complement):
    k = teacher_head.shape[-1]
    tail = lp[:, k:].log_softmax(-1) + log_complement
    return torch.cat((teacher_head, tail), -1)


def advantage(lp, teacher):
    return lp[:, :16].softmax(-1) * (teacher[:, :16] - lp[:, :16])

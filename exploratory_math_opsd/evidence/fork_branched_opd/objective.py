"""Union-support conditional reverse KL and first-fork trajectory operations."""
import torch

T = 1.1
TAU = 4.0


def union_rkl32_rows(student, teacher, k=32, temperature=T):
    with torch.no_grad():
        sid = student.detach().topk(k).indices
        tid = teacher.detach().topk(k).indices
        duplicate = (tid.unsqueeze(-1) == sid.unsqueeze(-2)).any(-1)
        ids = torch.cat((sid, tid), -1)
        valid = torch.cat((torch.ones_like(sid, dtype=torch.bool), ~duplicate), -1)

    def conditional(logits):
        values = logits.gather(-1, ids) / temperature
        return values.masked_fill(~valid, -torch.inf).log_softmax(-1)

    lp = conditional(student)
    lq = conditional(teacher.detach())
    delta = lp.masked_fill(~valid, 0) - lq.masked_fill(~valid, 0)
    return (lp.exp() * delta).sum(-1)


def first_fork(regrets):
    hits = (regrets > TAU).nonzero()
    return int(hits[0, 0]) if len(hits) else None


def splice(answer, index, continuation):
    return answer if index is None else answer[:index] + continuation

NAMES = ('entropy','teacher_forward_kl','teacher_reverse_kl','base_forward_kl','top1','student_mass32','teacher_mass32','stop_probability')
@torch.no_grad()
def metrics(s,t,b,eos):
    lp,lq,lb=[(x.float()/T).log_softmax(-1) for x in (s,t,b)]
    p,q=lp.exp(),lq.exp()
    ids=s.topk(32).indices
    return torch.stack([-(p*lp).sum(),(q*(lq-lp)).sum(),(p*(lp-lq)).sum(),
                        (lb.exp()*(lb-lp)).sum(),(s.argmax(-1)==t.argmax(-1)).sum(),
                        p.gather(-1,ids).sum(),q.gather(-1,ids).sum(),p[:,eos].sum()])

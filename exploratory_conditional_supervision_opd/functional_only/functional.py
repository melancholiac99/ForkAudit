import torch


@torch.no_grad()
def components(logp, advantage):
    lp = logp.double().log_softmax(-1)
    w = lp.exp()
    a = advantage.double()
    mass = a.sum(-1, keepdim=True) * w
    h = -w * (lp - (w * lp).sum(-1, keepdim=True))
    h = h - h.mean(-1, keepdim=True)
    norm = h.norm(dim=-1, keepdim=True)
    unit = h / torch.where(norm > 0, norm, 1.)
    entropy = ((a - mass) * unit).sum(-1, keepdim=True) * unit
    return mass, entropy, a - (mass + entropy)


@torch.no_grad()
def apply(batch, original, step, arm, directory):
    import json
    from pathlib import Path
    mask = batch.batch['response_mask'].bool()
    src = original[mask]
    m, e, r = components(batch.batch['student_top_k_log_probs'][mask], src)
    out = torch.zeros_like(original)
    out[mask] = (m + e).to(src)
    assert out.isfinite().all()
    with (Path(directory) / 'feedback.jsonl').open('a') as f:
        print(json.dumps(dict(step=step, positions=len(src), removed_energy=r.square().sum().item(),
                             relative_energy=(src-m).square().sum().item())), file=f)
    return out

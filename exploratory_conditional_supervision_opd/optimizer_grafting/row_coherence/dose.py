"""Equalize the change in row lengths for both alternatives of every triple."""
import torch


def budgets(size, triples, partner):
    if len(triples)==0:
        return size.clone()
    a, far, near = torch.as_tensor(triples, device=size.device).T
    b = far if partner=='far' else near
    x, y = size[a], size[b]
    radius = torch.hypot(x,y)
    chord = 2**0.5 * torch.minimum((x-size[far]).abs(), (x-size[near]).abs())
    angle = 2*torch.asin(chord/(2*radius)) * torch.sign(x-y)
    target = size.clone()
    target[a] = x*angle.cos()-y*angle.sin()
    target[b] = x*angle.sin()+y*angle.cos()
    torch.testing.assert_close(torch.hypot(target[a]-x,target[b]-y), chord)
    torch.testing.assert_close(torch.hypot(target[a],target[b]),radius)
    assert target.min()>=0
    return target

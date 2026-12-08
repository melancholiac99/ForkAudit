import math

import torch


def remove_temperature(base, shift):
    w = base.softmax(1)
    x = base - (w*base).sum(1, keepdim=True)
    y = shift - (w*shift).sum(1, keepdim=True)
    var = (w*x.square()).sum(1, keepdim=True)
    slope = (w*x*y).sum(1, keepdim=True) / torch.where(var > 0, var, 1.)
    return y - slope*x


def unqueried(s, t, post, query):
    """Pool every unordered pair on the frozen support, in bounded position chunks."""
    i, j = torch.triu_indices(16, 16, 1)
    totals = {}
    for a, b, z, r in zip(s.double().split(1024), t.double().split(1024),
                          post.double().split(1024), query.split(1024), strict=True):
        eligible = (i != r) & (j != r)
        gap = a[:, i]-a[:, j]
        target, shift = b-a, z-a
        for tag, y, x in [('raw', target, shift), ('adjusted', remove_temperature(a, target),
                                                    remove_temperature(a, shift))]:
            y, x = y[:, i]-y[:, j], x[:, i]-x[:, j]
            for scope, mask in [('all', eligible), ('near_tie', eligible & (gap.abs() <= math.log(1.1)))]:
                key = tag+'_'+scope
                tx, dx = y[mask], x[mask]
                old = tx.square().sum().item()
                new = (tx-dx).square().sum().item()
                sums = totals.setdefault(key, [0, 0., 0., 0, 0])
                for k, val in enumerate([len(tx), old, new, int((tx*dx > 0).sum()), int((tx != 0).sum())]):
                    sums[k] += val
    assert totals['raw_all'][0] == len(s)*105
    return {key: dict(pairs=n, mse_before=old/n, mse_after=new/n, mse_reduction=(old-new)/n,
                      toward_target=right/nonzero if nonzero else None, nonzero_targets=nonzero)
            for key, (n, old, new, right, nonzero) in totals.items() if n}

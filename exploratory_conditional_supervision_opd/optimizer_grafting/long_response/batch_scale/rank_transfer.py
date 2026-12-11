"""Borrow only donor order; spend the source tensor's unchanged magnitude multiset."""
import hashlib
import numpy as np
import torch


def rearrange(u, donor, seed, borrowed):
    # CPU: preserve GPU memory for the model, including the vocabulary matrix.
    src = u.flatten()
    ix = torch.nonzero(src, as_tuple=True)[0]
    if not ix.numel():
        return u.clone(), 0
    perm = torch.randperm(ix.numel(), generator=torch.Generator().manual_seed(seed))
    ix = ix[perm]
    strength = donor.flatten()[ix].abs()
    zeros = int((strength == 0).sum())
    if borrowed:
        ix = ix[strength.argsort(descending=True, stable=True)]
    out = torch.zeros_like(src)
    out[ix] = src[ix].sign() * src[ix].abs().sort(descending=True).values
    return out.view_as(u), zeros


@torch.no_grad()
def run(w, base, g, geom, all_rows, scores, length, qids, write):
    torch.set_num_threads(6)
    rows = {}; audits = {}
    for group, other in [('A','B'),('B','A')]:
        clip = geom[group+'_graft']['clip']
        for arm in ('random','borrow'):
            move2 = 0.; counts = []
            for name,p in w.items():
                x = g[group][name].cuda()*clip
                ref = x/(x.abs()+1e-8)
                orig = x*(ref.norm(dtype=torch.float64)/x.norm(dtype=torch.float64).clamp_min(1e-300)).to(x)
                seed = int.from_bytes(hashlib.sha256(('7128:'+group+':'+name).encode()).digest()[:8],'little')
                u, zeros = rearrange(orig.cpu(),g[other][name],seed,arm=='borrow')
                v = u.cuda()
                assert torch.equal(v.sign(),orig.sign())
                n0 = orig.norm(dtype=torch.float64).item()
                assert abs(v.norm(dtype=torch.float64).item()-n0) <= 1e-9*max(1,n0)
                counts.append([name,int(orig.count_nonzero()),zeros])
                old = base[name].cuda()
                p.copy_((old*(1-1e-6*.01)).add_(v,alpha=1e-6))
                move2 += (p-old).norm(dtype=torch.float64).item()**2
            key=group+'_'+arm
            rows[key]=scores().tolist()
            audits[key]=dict(displacement=move2**.5,blocks=counts)
        for arm in ('adam','graft'):
            key=group+'_'+arm
            rows[key]=all_rows[key]
    draw=np.random.default_rng(7128).integers(len(length),size=(10000,len(length)))
    def stat(x):
        return [float(x.sum()/length.sum()),*np.percentile(x[draw].sum(1)/length[draw].sum(1),[2.5,97.5])]
    contrasts={}
    for fold in ('A','B','mean'):
        def value(arm):
            sources='AB' if fold=='mean' else fold
            return np.mean([rows[f+'_'+arm] for f in sources],axis=0)
        gain=value('borrow')-value('random')
        gap=value('graft')-value('random')
        a,b=stat(gain),stat(gap)
        contrasts[fold]=dict(borrow_minus_random=a,original_minus_random=b,
                             borrow_minus_original=stat(gain-gap),
                             recovery=a[0]/b[0] if b[1]>0 else None)
    assert all(np.isfinite(v).all() for v in rows.values())
    write('rank_transfer.json',dict(rows=rows,held_lengths=length.tolist(),qids=qids,
                                   contrasts=contrasts,audits=audits))

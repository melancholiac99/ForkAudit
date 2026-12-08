import gzip
import json

import numpy as np
import torch

from design import DATA, HERE, read, routing, save, surfaces


def js_terms(p, q):
    m = (p+q)/2
    # xlogy handles zero target mass. Student softmax is strictly positive.
    return (torch.xlogy(p, p/m) + torch.xlogy(q, q/m))/2


def metric(p, q, u):
    p, q = p.double(), q.double()
    p = p/p.sum(-1, keepdim=True)
    q = q/q.sum(-1, keepdim=True)
    a, b = p[:,u].sum(-1,keepdim=True), q[:,u].sum(-1,keepdim=True)
    terms = js_terms(p, q)
    removed = terms[:,u].sum(-1) - js_terms(a,b).flatten()
    v = .5*(2*p/(p+q)).log()
    dv = torch.zeros_like(p)
    dv[:,u] = v[:,u] - .5*(2*a/(a+b)).log()
    g = p*(v - (p*v).sum(-1,keepdim=True))
    detail = p*(dv - (p*dv).sum(-1,keepdim=True))
    vals = dict(p_u=a.flatten(), q_u=b.flatten(), dense=terms.sum(-1), removed=removed,
                dense_g2=g.square().sum(-1), removed_g2=detail.square().sum(-1),
                effective_q_u=b.flatten().square()/q[:,u].square().sum(-1).clamp_min(1e-300))
    return vals,g,detail


def mask():
    t,s = surfaces()
    _,u = routing(t,s)
    return torch.tensor([i-3 for i in u])


def load_row(i):
    return [torch.load(DATA/f'{side}{i}.pt',map_location='cpu',weights_only=True) for side in ('s','t')]


def ratio_stats(x):
    d, e, g, v = x.sum(axis=0)
    return np.array([e/d, np.sqrt(v/g)])


def cosine_stats(d, e, dot):
    c = d + e - 2*dot
    return dict(dense_norm=float(d**.5), merged_norm=float(max(0,c)**.5),
                relative_removed=float((e/d)**.5), cosine=float((d-dot)/(d*c)**.5))


def head_stats(g, v, h):
    # Exact Frobenius products for the head gradient G = g.T @ h / n.
    n = len(h)
    kernel = (h@h.T)/n**2
    return cosine_stats(((g@g.T)*kernel).sum().item(), ((v@v.T)*kernel).sum().item(),
                        ((g@v.T)*kernel).sum().item())


def main():
    torch.set_num_threads(10)
    u = mask()
    teacher_vocab,student_vocab = surfaces()
    route,_ = routing(teacher_vocab,student_vocab)
    reachable = set(route)
    ur = torch.tensor([i for i in u.tolist() if i+3 in reachable])
    uz = torch.tensor([i for i in u.tolist() if i+3 not in reachable])
    records, totals, gs, vs, hs = [], [], [], [], []
    rows = read(DATA/'rows.json')
    for i,r in enumerate(rows):
        s,t = load_row(i)
        vals,g,v = metric(s['probs'],t['probs'],u)
        qr = t['probs'].double()
        pr = s['probs'].double()
        pr = pr/pr.sum(-1,keepdim=True)
        qr = qr/qr.sum(-1,keepdim=True)
        assert qr[:,uz].count_nonzero()==0
        # Inside a group with zero teacher mass, JSD is linear in student mass.
        # Its contribution is identical before and after pooling.
        vals['two_bin_removed'] = js_terms(pr[:,ur],qr[:,ur]).sum(-1) - js_terms(pr[:,ur].sum(-1),qr[:,ur].sum(-1))
        vals['p_unreachable'] = pr[:,uz].sum(-1)
        vals['within_u_disagreement'] = 2*vals['removed']/(vals['p_u']+vals['q_u'])
        assert (vals['two_bin_removed'] >= -1e-12).all()
        assert (vals['two_bin_removed'] <= vals['removed']+1e-12).all()
        assert min(vals['removed']) >= -1e-12
        vals['excluded_s'],vals['excluded_t'] = s['excluded'],t['excluded']
        # Sensitivity with one additional pooled noncontent event.
        p,q = [a['probs'].double()*(1-a['excluded'][:,None]) for a in (s,t)]
        p = torch.cat([p,s['excluded'][:,None].clamp_min(1e-100)],1)
        q = torch.cat([q,t['excluded'][:,None].clamp_min(0)],1)
        sens,_,_ = metric(p,q,u)
        vals.update(pooled_removed=sens['removed'],pooled_dense=sens['dense'])
        for k,site in enumerate(r['sites']):
            records.append(dict(id=r['id'], student_index=site[0],teacher_index=site[1],
                                **{name:float(arr[k]) for name,arr in vals.items()}))
        totals.append([float(vals[key].sum()) for key in ('dense','removed','dense_g2','removed_g2')])
        gs.append(g); vs.append(v); hs.append(s['h'].double())
    with (HERE/'positions.jsonl.gz').open('wb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as packed:
            for r in records:
                packed.write((json.dumps(r,allow_nan=False)+'\n').encode())
    x = np.asarray(totals)
    idx = np.random.default_rng(42).integers(0,len(x),(5000,len(x)))
    ci = np.quantile([ratio_stats(x[j]) for j in idx],[.025,.975],axis=0).T
    a = {key:np.array([r[key] for r in records]) for key in records[0] if key not in ('id','student_index','teacher_index')}
    summary = {key:dict(mean=arr.mean(),median=np.median(arr),p90=np.quantile(arr,.9),max=arr.max()) for key,arr in a.items()}
    pooled_ratio = a['pooled_removed'].sum()/a['pooled_dense'].sum()
    g,v,h = [torch.cat(blocks) for blocks in (gs,vs,hs)]
    sizes = [len(x) for x in gs]
    assert len(set(sizes)) == 1
    block = 8*sizes[0]
    save(HERE/'results.json',dict(summary=summary, ratios=ratio_stats(x).tolist(),question_bootstrap_ci=ci.tolist(),
        pooled_loss_fraction=pooled_ratio, q_u_above_1pct=int((a['q_u']>=.01).sum()),
        q_u_above_5pct=int((a['q_u']>=.05).sum()), head=head_stats(g,v,h),
        head_blocks=[head_stats(g[i:i+block],v[i:i+block],h[i:i+block]) for i in range(0,len(h),block)]))


if __name__ == '__main__':
    main()

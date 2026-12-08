"""Compare full-parameter gradients and fresh AdamW steps without a checkpoint write."""
import argparse
import gc

import torch

from analyze import cosine_stats, load_row, mask, metric
from design import DATA, HERE, STUDENT, read, save
from score import model


def partitions(net, budget=900_000_000):
    groups, group, count = [], [], 0
    for p in net.parameters():
        if group and count+p.numel() > budget:
            groups.append(group)
            group, count = [], 0
        group.append(p)
        count += p.numel()
    return groups + [group]


def batch(rows, indices):
    xs, selected, qs, ps = [], [], [], []
    for j in indices:
        r = rows[j]
        col = [r['ns']+a-1 for a,_ in r['sites'][:4]]
        xs.append(torch.tensor(r['s'][:max(col)+1]))
        selected.append(col)
        s,t = load_row(j)
        ps.append(s['probs'][:4]); qs.append(t['probs'][:4])
    pad = torch.nn.utils.rnn.pad_sequence(xs,batch_first=True)
    attn = torch.arange(pad.shape[1])[None,:] < torch.tensor(list(map(len,xs)))[:,None]
    return pad,attn,torch.tensor(selected),torch.cat(ps),torch.cat(qs)


def moment(a,b):
    return [torch.dot(a,a).item(),torch.dot(b,b).item(),torch.dot(a,b).item()]


def measure(net, data, groups, u, scales):
    ids,attention,idx,stored,q = data
    accum = torch.zeros((3,3),dtype=torch.float64)
    max_error = 0.
    for group in groups:
        net.requires_grad_(False)
        for p in group:
            p.requires_grad_(True)
        h = net.model(input_ids=ids,attention_mask=attention,use_cache=False).last_hidden_state
        logits = net.lm_head(h[torch.arange(len(idx))[:,None],idx]).reshape(len(q),-1)[:,3:32000]
        with torch.no_grad():
            pcur = logits.double().softmax(-1)
            max_error = max(max_error,(pcur-stored).abs().max().item())
            _,g,detail = metric(pcur,q,u)
        a = torch.autograd.grad(logits,group,grad_outputs=g.float()/len(q),retain_graph=True)
        b = torch.autograd.grad(logits,group,grad_outputs=detail.float()/len(q))
        with torch.no_grad():
            for weight,full,extra in zip(group,a,b):
                for w,x,y in zip(weight.reshape(-1).split(524288),full.reshape(-1).split(524288),extra.reshape(-1).split(524288)):
                    x, y = x.double(),y.double()
                    accum[0] += torch.tensor(moment(x,y),dtype=torch.float64)
                    d = x * scales[0]
                    c = (x-y) * scales[1]
                    d = d / (d.abs()+1e-8)
                    c = c / (c.abs()+1e-8)
                    diff = d-c
                    accum[1] += torch.tensor(moment(d,diff),dtype=torch.float64)
                    decay = .01*w.double()
                    accum[2] += torch.tensor(moment(d+decay,diff),dtype=torch.float64)
        del a,b,h,logits
        gc.collect()
    assert max_error < .001, max_error
    return [cosine_stats(*v.tolist()) for v in accum], max_error


def main(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    net = model(STUDENT)
    groups = partitions(net)
    rows,u = read(DATA/'rows.json'),mask()
    results = []
    for i in range(0,6,2):
        data = batch(rows,[i,i+1])
        res,err = measure(net,data,groups,u,(1.,1.))
        scales = [min(1.,1./(res[0][k]+1e-6)) for k in ('dense_norm','merged_norm')]
        if min(scales)<1:
            res,err = measure(net,data,groups,u,scales)
        for update in res[1:]:
            for k in ('dense_norm','merged_norm'):
                update[k] *= 1e-6
        item=dict(questions=[r['id'] for r in rows[i:i+2]],sites=8,clip_scales=scales,gradient=res[0],
                  adam_no_decay=res[1],adamw=res[2],max_probability_replay_error=err)
        results.append(item)
        print(item,flush=True)
    save(HERE/'updates.json',dict(parameters=sum(p.numel() for p in net.parameters()),batches=results))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--threads',type=int,default=12)
    main(parser.parse_args().threads)

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'block_transfer'))
from measure import BASE, ROOT, WORK, snapshots, inputs, current_rows, load_net, logp, objective, dump

SEEDS=(20261210,20261211,20261212)

def run(step):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    graft,old,adam,mom,var=snapshots(step,'cuda')
    meta=json.loads((ROOT/f'formal/snapshots/{step}/0.json').read_text())
    b1,b2=meta['betas']
    model=load_net(BASE,'cuda')
    params=dict(model.named_parameters())
    for n,p in params.items(): p.data.copy_(old.get_parameter(n))
    rows=current_rows(model,inputs(),step)
    ref=json.loads((HERE.parent/'block_transfer'/f'step{step}-current.json').read_text())
    indices={str(r['qid']):i for i,r in enumerate(rows)}
    teacher=load_net(BASE.parent/'teacher','cuda')
    panel=[]
    with torch.no_grad():
        for row in rows:
            p,ix=logp(model,row).topk(16)
            q=logp(teacher,row).gather(1,ix)
            panel.append((p,ix,p.double().softmax(1)*(q-p).double()))
    del teacher
    tmp=WORK.parent/'amplitude-permutation'/str(step)
    tmp.mkdir(exist_ok=True,parents=True)
    halves=[f['source'] for f in ref['folds']]
    assert not set(halves[0])&set(halves[1]) and len(indices)==32
    for fold,ids in enumerate(halves):
        for q in ids:
            i=indices[q]
            _,ix,adv=panel[i]
            (logp(model,rows[i]).gather(1,ix).double()*adv).sum(1).mean().div(len(ids)).backward()
        if fold==0:
            for n,p in params.items():
                torch.save(p.grad.cpu(),tmp/f'{n}.pt')
                p.grad=None
    print('held gradients ready',flush=True)
    blocks={}
    # count, YY, ZZ, YZ, graft energy, Adam energy, graft projection, Adam projection
    bins=np.zeros((11,8))
    with torch.no_grad():
        for j,(n,p) in enumerate(params.items()):
            z=p.grad.flatten()
            y=torch.load(tmp/f'{n}.pt',map_location='cuda').flatten()
            m=-mom.get_parameter(n).cuda().flatten()
            a=m/(1-b1**step)/(var.get_parameter(n).cuda().flatten().sqrt()/(1-b2**step)**.5+meta['eps'])
            rad=meta['lr']*a.norm(dtype=torch.float64).item()
            norm=m.norm(dtype=torch.float64).item()
            scale=rad/norm if norm else 0.
            local=np.zeros((11,8))
            ix=m.nonzero().flatten()
            order=ix[m[ix].abs().argsort(stable=True)]
            del ix
            expected=np.zeros(2); signed=np.zeros(2); absolute=0.
            for k,group in enumerate([*order.tensor_split(10),(m==0).nonzero().flatten()]):
                for sel in group.split(1<<20):
                    if not sel.numel():continue
                    u,v=y[sel].double(),z[sel].double()
                    raw=m[sel].double()
                    g=raw*scale
                    adapt=a[sel].double()*meta['lr']
                    h=(u+v)*.5
                    local[k]+=np.array([sel.numel(),u.dot(u).item(),v.dot(v).item(),u.dot(v).item(),
                        g.dot(g).item(),adapt.dot(adapt).item(),g.dot(h).item(),adapt.dot(h).item()])
                    signed += [g.dot(u).item(),g.dot(v).item()]
                    expected += [raw.sign().dot(u).item(),raw.sign().dot(v).item()]
                    absolute+=raw.abs().sum().item()
            expected*=scale*absolute/max(1,order.numel())
            bins+=local
            blocks[n]=dict(scale=scale,expected=expected.tolist(),actual=signed.tolist(),bins=local.tolist())
            p.grad=None
            del order,y,z,m,a
    reference=np.array([[r[0] for r in f['stats']] for f in ref['folds']]).sum(1)
    measured=np.array([v['actual'] for v in blocks.values()]).sum(0)
    np.testing.assert_allclose(measured,reference,rtol=0.003,atol=1e-6)
    dump(HERE/f'geometry{step}.json',dict(blocks=blocks,bins=bins.tolist(),reference=reference.tolist()))
    arms={}
    with torch.no_grad():
        for arm in ('graft','adam',*SEEDS):
            motion=0.
            for n,p in params.items():
                prior=old.get_parameter(n).cuda()
                if arm in ('graft','adam'): p.copy_((graft if arm=='graft' else adam).get_parameter(n))
                else:
                    m=-mom.get_parameter(n).cuda().flatten()
                    ix=m.nonzero().flatten()
                    seed=int.from_bytes(hashlib.sha256(f'{arm}:{n}'.encode()).digest()[:8],'little')
                    gen=torch.Generator(device='cuda').manual_seed(seed)
                    perm=torch.randperm(len(ix),device='cuda',generator=gen)
                    v=m.clone()
                    v[ix]=m[ix].sign()*m[ix[perm]].abs()
                    assert torch.equal(v.sign(),m.sign())
                    np.testing.assert_allclose(v.norm(dtype=torch.float64).item(),m.norm(dtype=torch.float64).item(),rtol=1e-8)
                    p.copy_(prior*(1-meta['lr']*meta['wd']))
                    p.add_(v.view_as(p),alpha=blocks[n]['scale'])
                    del m,ix,perm,v
                motion+=(p-prior).norm(dtype=torch.float64).item()**2
            gains=[]
            for row,(p0,ix,adv) in zip(rows,panel):
                shift=(logp(model,row).gather(1,ix)-p0).double()
                gains.append((objective(shift,adv)-adv).sum(1).mean().item())
            arms[str(arm)]=dict(gains=gains,motion=motion**.5)
            dump(HERE/f'finite{step}.json',dict(arms=arms,qids=list(indices),folds=halves))
            print(arm,np.mean(gains),flush=True)

if __name__=='__main__':run(int(sys.argv[1]))

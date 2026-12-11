"""One frozen global-momentum update, using identical pre-step weights and moments."""
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'block_transfer'))
from measure import load_net,logp,objective,inputs
from experiment import Snapshot,dump
from restore import BASE,restore
from snapshot import ROOT

@torch.no_grad()
def main(step=25, mlp=False):
    assert step in (1,25)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    rows=inputs()
    ids=[str(r['qid']) for r in rows]
    manifest=json.loads((HERE.parent/'fusion/panel.json').read_text())
    assert ids==manifest['questions']
    folder=ROOT/'formal/snapshots'/str(step)
    metas=[json.loads((folder/f'{i}.json').read_text()) for i in range(4)]
    meta=metas[0]; lr,wd=meta['lr'],meta['wd']
    scales={}
    for m in metas:
        assert (m['lr'],m['wd'],m['betas'])==(lr,wd,meta['betas'])
        for e in m['entries']:
            assert scales.setdefault(e['name'],e['scale'])==e['scale']
    student=load_net(BASE,'cpu')
    shapes={k:p.shape for k,p in student.named_parameters()}
    # Restore validates all five archived field hashes; keep only post, old, and m.
    graft,old,unused_adam,mom=[Snapshot(shapes) for _ in range(4)]
    torch.cuda.set_per_process_memory_fraction(.012)
    print('Restoring verified archive',flush=True)
    restore(folder,0,[graft,old,unused_adam,mom])
    del unused_adam
    stats={}; energy=budget=0.
    for name,p in student.named_parameters():
        m=mom.get_parameter(name)
        power=m.norm(dtype=torch.float64).item()**2
        rad=lr*scales[name]*math.sqrt(power)
        energy+=power;budget+=rad**2
        stats[name]=dict(moment_norm=math.sqrt(power),graft_radius=rad)
        p.copy_(old.get_parameter(name))
    eta=math.sqrt(budget/energy)
    teacher=load_net(BASE.parent/'teacher','cpu')
    panel=[]
    for row in rows:
        lp,ix=logp(student,row).topk(16)
        tq=logp(teacher,row).gather(1,ix)
        panel.append((lp,ix,lp.double().softmax(1)*(tq-lp).double()))
    del teacher
    arch=json.loads((HERE.parent/'fusion'/f'step{step}.json').read_text())['arms']['0.0']
    scores={};motion={}
    if mlp:
        from mlp_budget import budgets
        assert step==25
        names=list(stats)
        for n in names:stats[n]['global_radius']=eta*stats[n]['moment_norm']
        # 3-bit code: share, MLP-internal allocation, non-MLP allocation.
        radii={k:dict(zip(names,budgets(stats,names,tuple(map(int,k))))) for k in ('100','010','011','101')}
    for arm in (('graft','global','100','010','011','101') if mlp else ('graft','global')):
        dist=0.; adapt2=0.
        for name,p in student.named_parameters():
            before=old.get_parameter(name)
            if arm=='graft':
                p.copy_(graft.get_parameter(name))
            else:
                scale=eta if arm=='global' else (radii[arm][name]/stats[name]['moment_norm'] if stats[name]['moment_norm'] else 0.)
                p.copy_(before).mul_(1-lr*wd).add_(mom.get_parameter(name),alpha=-scale)
                stats[name]['global_radius']=eta*stats[name]['moment_norm']
                adapt2+=(scale*stats[name]['moment_norm'])**2
            for a,b in zip(p.flatten().split(1<<20),before.flatten().split(1<<20)):
                dist+=(a.double()-b.double()).square().sum().item()
        motion[arm]=math.sqrt(dist)
        scores[arm]=[float((objective((logp(student,r).gather(1,ix)-lp).double(),a)-a).sum(1).mean())
                     for r,(lp,ix,a) in zip(rows,panel,strict=True)]
        print(arm,np.mean(scores[arm]),motion[arm],flush=True)
    np.testing.assert_allclose(adapt2,budget,rtol=1e-10)
    np.testing.assert_allclose(motion['graft'],arch['actual_norm'],rtol=1e-6)
    np.testing.assert_allclose(scores['graft'],arch['finite'],atol=3e-5,rtol=0)
    diff=np.subtract(scores['global'],scores['graft'])
    draw=np.random.default_rng(42).integers(32,size=(10000,32))
    ci=[float(diff.mean()),*np.percentile(diff[draw].mean(1),[2.5,97.5])]
    if mlp:
        ref=json.loads((HERE/'results.json').read_text())
        for k in ('graft','global'):
            np.testing.assert_allclose(scores[k],ref['per_question'][k],atol=3e-5,rtol=0)
        contrasts={}
        for a,b in [('100','graft'),('010','graft'),('011','global'),('101','global'),('global','graft')]:
            d=np.subtract(scores[a],scores[b])
            contrasts[a+' minus '+b]=[d.mean(),*np.percentile(d[draw].mean(1),[2.5,97.5])]
        dump(HERE/'mlp_finite.json',dict(qids=ids,scores=scores,actual_norm=motion,contrasts=contrasts))
        return
    dump(HERE/('results.json' if step==25 else 'base.json'),dict(step=step,qids=ids,source=manifest,per_question=scores,actual_norm=motion,
         adaptive_norm=math.sqrt(budget),scale_on_raw_m=eta,scale_on_bias_corrected_m=eta*(1-meta['betas'][0]**step),global_minus_graft=ci,blocks=stats,
         archive_max_abs_error=float(np.max(np.abs(np.subtract(scores['graft'],arch['finite'])))),
         snapshot_manifest_sha256=[hashlib.sha256((folder/f'{i}.json').read_bytes()).hexdigest() for i in range(4)]))
    (HERE/('REPORT.md' if step==25 else 'BASE_REPORT.md')).write_text(f"""# Step {step}: Adam tensor budgets versus global momentum

Same frozen first-generation history, 339 tensors, 32 fixed Base prefixes; no new training.
Held-out native-A surrogate gain (larger is better): Grafting {np.mean(scores['graft']):.7f};
global momentum {np.mean(scores['global']):.7f}. Global minus Grafting: {ci[0]:+.7f}
(paired question bootstrap 95% interval [{ci[1]:+.7f}, {ci[2]:+.7f}]).
Matched pre-decay adaptive norm {math.sqrt(budget):.7f}; actual FP32 displacement:
Grafting {motion['graft']:.7f}, global {motion['global']:.7f}.

This tests tensor-length allocation at one checkpoint. The global scalar uses the
reference optimizer's total norm; this is not a standalone tuned SGD training run.
""")

if __name__=='__main__': main(int(sys.argv[1]) if len(sys.argv)>1 else 25,'--mlp' in sys.argv[2:])

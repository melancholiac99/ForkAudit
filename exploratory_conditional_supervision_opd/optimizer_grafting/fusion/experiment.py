import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'training'))
from restore import BASE, restore
from train import ROOT
from probe import objective
ALPHAS = (0., .25, .5, .75, 1.)
STEPS = (1, 5, 10, 25, 50)

def dump(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)

def inputs():
    import hashlib
    folder = BASE.parents[1]/'conditional-feedback'
    data = torch.load(folder/'calibration.pt', map_location='cpu')
    ids = [str(r['qid']) for r in data]
    old = torch.load(folder/'diagnostic.pt', map_location='cpu')
    train = pq.read_table(BASE.parent/'train.parquet', columns=['extra_info']).to_pylist()
    assert len(set(ids)) == len(data) == 32 and all(len(r['answer'])==64 for r in data)
    assert set(ids).isdisjoint(str(r['qid']) for r in old)
    assert set(ids).isdisjoint(str(r['extra_info']['index']) for r in train)
    assert {tuple(r['prompt']) for r in data}.isdisjoint(tuple(r['prompt']) for r in old)
    manifest=dict(questions=ids, source_sha256=hashlib.sha256((folder/'calibration.pt').read_bytes()).hexdigest())
    path=HERE/'panel.json'
    if path.exists(): assert json.loads(path.read_text())==manifest
    else: dump(path,manifest)
    return data

def net(path):
    return AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32,attn_implementation='sdpa').eval().cuda()

def logp(model,row):
    seq=torch.tensor([row['prompt']+row['answer'].tolist()],device='cuda')
    return model(seq,use_cache=False,logits_to_keep=65).logits[0,:-1].log_softmax(-1)

class Snapshot:
    def __init__(self,shapes):
        self.arrays={k:torch.empty(v,dtype=torch.float32,device='cpu') for k,v in shapes.items()}
    def get_parameter(self,name):
        return self.arrays[name]

def dot(x,y):
    return torch.dot(x.reshape(-1).double(),y.reshape(-1).double()).item()

def measure(step):
    torch.set_float32_matmul_precision('highest')
    rows=inputs()
    model=net(BASE)
    snapshots=[Snapshot({n:p.shape for n,p in model.named_parameters()}) for _ in range(5)]
    root=ROOT/'formal/snapshots'/str(step)
    restore(root,0,snapshots)
    graft,old,adam,mom,var=[x.arrays for x in snapshots]
    receipt=json.loads((root/'0.json').read_text())
    lr,wd,eps=receipt['lr'],receipt['wd'],receipt['eps']
    b1,b2=receipt['betas']
    def reset(weights):
        with torch.no_grad():
            for n,p in model.named_parameters():p.copy_(weights[n])
    reset(old)
    teacher=net(BASE.parent/'teacher')
    panel=[]
    with torch.no_grad():
        for row in rows:
            p,ids=logp(model,row).topk(16)
            q=logp(teacher,row).gather(1,ids)
            a=p.double().softmax(1)*(q-p).double()
            panel.append((p,ids,a))
    del teacher
    for row,(p,ids,a) in zip(rows,panel):
        # Exact gradient of the frozen ratio objective at ratio one.
        (logp(model,row).gather(1,ids).double()*a).sum(1).mean().div(len(rows)).backward()
    h={n:p.grad.detach().cpu() for n,p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    stats={}
    for alpha in ALPHAS:
        proj=motion=tangent=0.
        mismatch=0.
        with torch.no_grad():
            for n,param in model.named_parameters():
                m=mom[n].cuda()
                adam_dir=(m/(1-b1**step))/(var[n].cuda().sqrt()/(1-b2**step)**.5+eps)
                length=adam_dir.norm(dtype=torch.float64).item()
                mlen=m.norm(dtype=torch.float64).item()
                prior=old[n].cuda()
                grad=h[n].cuda()
                if length:
                    dg=m/mlen
                    da=adam_dir/length
                    mix=dg*(1-alpha)+da*alpha
                    mix=mix/mix.norm(dtype=torch.float64).item()
                    if alpha==0:
                        tangent-=lr*length*(dot(grad,da)-dot(dg,da)*dot(grad,dg))
                    mismatch=max(mismatch,abs(mix.norm(dtype=torch.float64).item()-1))
                if alpha in (0,1):
                    param.copy_((graft if alpha==0 else adam)[n])
                else:
                    param.copy_(prior*(1-lr*wd))
                    if length: param.add_(mix,alpha=-lr*length)
                delta=param-prior
                proj+=dot(grad,delta)
                motion+=dot(delta,delta)
            assert mismatch<1e-5
            gains=[]
            for row,(p,ids,a) in zip(rows,panel):
                shift=(logp(model,row).gather(1,ids)-p).double()
                gains.append((objective(shift,a)-a).sum(1).mean().item())
            stats[str(alpha)]=dict(projection=proj,actual_norm=motion**.5,finite=gains,
                                   max_relative_block_norm_error=mismatch)
            if alpha==0:stats[str(alpha)]['endpoint_derivative']=tangent
    orig=json.loads((ROOT/f'probe-{step}.json').read_text())['move_norms_adam_graft']
    np.testing.assert_allclose([stats['1.0']['actual_norm'],stats['0.0']['actual_norm']],orig,rtol=1e-6)
    dump(HERE/f'step{step}.json',dict(step=step,arms=stats))

def report():
    rng=np.random.default_rng(42); draw=rng.integers(32,size=(10000,32))
    out={}
    lines=['# 块内方向融合冻结诊断','','32 道独立于原 graft 探针及训练题的 DAPO 题。表中为真实留出目标平均改善量。','',
           '| 步 | 纯 graft | α=.25 | α=.5 | α=.75 | 纯 Adam | 端点导数 |','|---:|---:|---:|---:|---:|---:|---:|']
    for step in STEPS:
        arms=json.loads((HERE/f'step{step}.json').read_text())['arms']
        means=[np.mean(arms[str(a)]['finite']) for a in ALPHAS]
        pooled={}
        for a in (0.,1.):
            d=np.array(arms['0.5']['finite'])-arms[str(a)]['finite']
            pooled[str(a)]=[float(d.mean()),*np.quantile(d[draw].mean(1),[.025,.975]).tolist()]
        out[str(step)]=pooled
        lines.append('| '+' | '.join([str(step),*[f'{v:+.6f}' for v in means],f"{arms['0.0']['endpoint_derivative']:+.6f}"])+' |')
    ok=all(v[1]>0 for v in out['25'].values())
    lines+=['',f'第 25 步主比较通过：{ok}。两项配对区间及逐题结果见 JSON。区间条件于同一条训练轨迹。']
    lines += ['', '| 第 25 步主比较 | 配对差值 | 按题配对 95% 区间 |',
              '|---|---:|---:|']
    for endpoint, name in [('0.0','纯 Grafting'), ('1.0','纯 Adam')]:
        point, lower, upper = out['25'][endpoint]
        lines.append(f'| 等权融合减去{name} | {point:+.8f} | [{lower:+.8f}, {upper:+.8f}] |')
    lines += ['', '早期第 1、5、10 步，等权融合的平均改善均低于纯 Grafting。第 50 步等权融合相对纯 Grafting 的区间跨零。'
              '第 25 步的正结果支持两个方向在该检查点具有互补作用。五个检查点均取自同一条 Grafting 训练轨迹，'
              '这里衡量一次候选更新的留出 OPD 目标，尚无方向融合的长期训练或任务准确率结果。']
    dump(HERE/'results.json',dict(midpoint_minus_endpoints=out,primary_pass=ok))
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    if sys.argv[1]=='panel':inputs()
    elif sys.argv[1]=='report':report()
    else:measure(int(sys.argv[1]))

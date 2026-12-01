"""Summarize all supervised positions; run the registered endpoint with historical controls."""
import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
from train import HERE,OUT,ROOT,WORK,link
from objective import FIELDS
from launch import evaluate,read,save,sha

ARM='R-TCR@100'
CONTROLS=('B','R-noclip@100','R-lambda0@100','R-lambda05@100','R@100','R-lambda15@100')
TRAJ=HERE.parent/'trajectory_audit/lambda_efficiency'


def describe(x):
    data=dict(positions=len(x))
    if not len(x): return data
    h={k:x[:,i] for i,k in enumerate(FIELDS)}
    for k in ('conflict','projected','fp64','has','p_A','q_A','entropy','full_kl','clipped_kl'):
        data[k+'_mean']=float(h[k].mean(dtype='f8'))
    c=h['cos_defined']>0
    data['cos_undefined']=int((~c).sum())
    for k in ('cos_before','cos_after'):
        data[k]=float(h[k][c].mean(dtype='f8')) if c.any() else None
    for k in ('migration_error','fit_violation','sum_error','coef'):
        data['max_'+k]=float(h[k].max())
    a=h['projected']>0
    data['min_projected_denominator']=float(h['perp_norm2'][a].min()) if a.any() else None
    for k,num,den in [('correction_over_group_l1','correction_l1','group_l1'),('correction_over_group_l2','correction_l2','group_l2'),('new_over_old_l2','new_l2','old_l2')]:
        n=float(h[num].sum(dtype='f8')); d=float(h[den].sum(dtype='f8'))
        data[k]=n/d if d else None
    valid=h['ratio_defined']>0
    data['norm_ratio_undefined']=int((~valid).sum())
    data['ratio_p50_p90_p99_max']=np.percentile(h['ratio'][valid],[50,90,99,100]).tolist() if valid.any() else []
    return data


def monitoring():
    rows=[json.loads(l) for r in range(4) for l in (OUT/f'stats-{r}.jsonl').read_text().splitlines()]
    def pack(x,g):
        total=sum(v['stop']+v['length'] for v in g)
        return dict(all=describe(x),nonempty=describe(x[x[:,0]>0]),mean_length=sum(v['generated_tokens'] for v in g)/total,
                    natural=sum(v['stop'] for v in g)/total,cap=sum(v['length'] for v in g)/total)
    steps={}; windows={}; pending=[]; gen=[]
    for k in range(1,101):
        sub=[r for r in rows if r['step']==k]
        assert len(sub)==8 and sum(r['stop']+r['length'] for r in sub)==32
        parts=[]
        for rank in range(4):
            for micro in range(2):
                with np.load(OUT/f'positions-{k}-{rank}-{micro}.npz') as z:parts.append(z['records'])
        x=np.concatenate(parts)
        assert len(x)==sum(r['positions'] for r in sub)
        steps[k]=pack(x,sub)
        pending.append(x); gen.extend(sub)
        if k%25==0:
            windows[k]=pack(np.concatenate(pending),gen); pending=[];gen=[]
    return dict(steps=steps,windows=windows)


def endpoint():
    link(ROOT/'run/evaluation'/ARM,WORK/'evaluation')
    rec=evaluate(ROOT,dict(os.environ),ARM,'aime24',1001)
    assert rec['adapter_sha256']==read(OUT/'trained.json')['adapters']['100']
    sys.path.insert(0,str(WORK.parent/'ordinary-opd/cpu-libs'))
    sys.path.insert(0,str(TRAJ))
    import measure
    import summarize
    measure.HERE=HERE
    measure.init()
    scores={}; summaries={}; sources={}
    for name in (ARM,*CONTROLS):
        folder=ROOT/'run/evaluation'/name/'aime24'
        receipt=read(folder/'1001.receipt.json')
        assert sha(folder/'1001.json')==receipt['sha256']
        archive=TRAJ/f'aime24_{name}.jsonl.gz'
        if not archive.exists():
            archive=HERE/archive.name
            if not archive.exists():measure.cell(('aime24',name))
        with gzip.open(archive,'rt') as f:rs=list(map(json.loads,f))
        assert len(rs)==360 and all(r['archive']==receipt['sha256'] for r in rs)
        order=[(r['hash'],r['j']) for r in rs]
        if name==ARM:ref=order
        assert order==ref and len(set(ref))==360
        scores[name]=np.asarray([r['official_budget'] for r in rs],dtype=float).reshape(30,12,-1).mean(1)*100
        assert abs(scores[name][:,-1].mean()-receipt['rate'])<.011
        summaries[name]=summarize.group(rs,'aime24');sources[name]=receipt
    ids=np.random.default_rng(20261124).integers(0,30,(10000,30))
    diff={}
    for m in CONTROLS:
        v=scores[ARM]-scores[m]
        diff[m]=dict(pp=v.mean(0).tolist(),interval95=np.percentile(v[ids].mean(1),[2.5,97.5],axis=0).T.tolist())
    return dict(receipts=sources,summary=summaries,paired=diff,budgets=measure.BUDGET['aime24'])


def main():
    monitors=monitoring()
    save(HERE/'training_metrics.json',monitors)
    with (OUT/'train.log').open('rb') as f,gzip.open(HERE/'train.log.gz','wb') as dest:shutil.copyfileobj(f,dest)
    evaluation=endpoint()
    save(HERE/'final.json',dict(training=read(OUT/'trained.json'),monitoring=monitors,evaluation=evaluation))
    lines=['# R-TCR@100','', '|对照|准确率|TCR 减对照，百分点|题级配对 95% 区间|','|---|---:|---:|---:|']
    summary=evaluation['summary']
    for m,v in evaluation['paired'].items():
        lo,hi=v['interval95'][-1]
        lines.append(f"|{m}|{summary[m]['accuracy']:.2%}|{v['pp'][-1]:+.2f}|[{lo:+.2f}, {hi:+.2f}]|")
    s=summary[ARM]; e=s['explicit']; seg=s['segments'][0]
    lines+=['',f"TCR 准确率 {s['accuracy']:.2%}，平均长度 {s['length']['mean']:.0f}，自然结束 {1-s['cap']:.2%}，token/正确答案 {s['tokens_per_correct']}。",
            f"首次可观测正确候选平均位置 {e['first_right_mean']}（仅含命中的回答）。错→对事件 {e['wr']}，对→错 {e['rw']}，重复 8-gram 覆盖率 {seg['cov8']/seg['n']:.2%}。",
            '', '|预算|TCR|R@100|配对点差及95%区间（百分点）|','|---:|---:|---:|---:|']
    for j,b in enumerate(evaluation['budgets']):
        r=evaluation['paired']['R@100'];lo,hi=r['interval95'][j]
        lines.append(f"|{b}|{s['budget'][j]:.2%}|{summary['R@100']['budget'][j]:.2%}|{r['pp'][j]:+.2f} [{lo:+.2f}, {hi:+.2f}]|")
    lines+=['','|窗口末步|投影率（全部）|非空位置余弦前/后|完整梯度范数比 P99 / max|迁移残差最大值|自然结束|教师 FKL|','|---:|---:|---:|---:|---:|---:|---:|']
    for k,w in monitors['windows'].items():
        a=w['all']; n=w['nonempty']; pct=a['ratio_p50_p90_p99_max']
        lines.append(f"|{k}|{a['projected_mean']:.2%}|{n['cos_before']:.3f} / {n['cos_after']:.3f}|{pct[2]:.3f} / {pct[3]:.3f}|{a['max_migration_error']:.3g}|{w['natural']:.2%}|{a['full_kl_mean']:.4f}|")
    lines+=['','逐位置约束适用于固定 mask 和直接 logit 更新。单种子，预算曲线由同一批回答回切。各预算下与所有对照的配对区间、分母及训练诊断详见 final.json。']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    subprocess.run(['git','add','--','.'],cwd=HERE,check=True)
    subprocess.run(['git','-c','user.name=ForkAudit','-c','user.email=forkaudit@localhost','commit','-m','Report R-TCR training constraints and paired AIME24 endpoint'],cwd=HERE,check=True)

if __name__=='__main__':main()

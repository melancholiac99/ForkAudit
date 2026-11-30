import json
from pathlib import Path
import numpy as np
from probe import HERE,WORK,sha


def describe(x):
    return dict(n=len(x),mean=float(x.mean()),quantiles=dict(zip(('p10','p25','median','p75','p90'),np.quantile(x,[.1,.25,.5,.75,.9]).tolist()))) if len(x) else dict(n=0,mean=None,quantiles={})


def pct(x):
    return f'{100*x:.2f}%'


def main():
    files=sorted(WORK.glob('[0-9]*.npz'),key=lambda p:int(p.stem))
    assert len(files)==1500
    raw=HERE/'raw';raw.mkdir(exist_ok=True)
    manifest={}
    arrays={}
    for start in range(0,len(files),100):
        batch={}
        for p in files[start:start+100]:
            with np.load(p) as z:
                n=len(z['n0'])
                assert all(len(z[k])==n for k in z.files)
                for k in z.files:batch.setdefault(k,[]).append(z[k])
                batch.setdefault('task',[]).append(np.full(n,int(p.stem),np.int32))
                batch.setdefault('position',[]).append(np.arange(n,dtype=np.int16))
        vals={k:np.concatenate(v) for k,v in batch.items()}
        dest=raw/f'positions-{start//100:02d}.npz'
        np.savez_compressed(dest,**vals)
        manifest[dest.name]=sha(dest)
        for k,v in vals.items():arrays.setdefault(k,[]).append(v)
    x={k:np.concatenate(v) for k,v in arrays.items()}
    n=len(x['task'])
    assert n==1185192
    qids,ix=np.unique(x['task'],return_inverse=True)
    def paired_ci(delta,valid):
        den=np.bincount(ix,weights=valid,minlength=len(qids))
        num=np.bincount(ix,weights=delta*valid,minlength=len(qids))
        rng=np.random.default_rng(20261124);out=[]
        for _ in range(100):
            ids=rng.integers(len(qids),size=(100,len(qids)))
            out.extend(num[ids].sum(1)/den[ids].sum(1))
        return np.quantile(out,[.025,.975]).tolist()
    fixed={}
    for a in (0,100):
        nonempty=x[f'n{a}']>0
        b,p,r=[x[f'A{a}_p{k}'] for k in (0,100,200)]
        keep=nonempty&(b>=1e-8)
        tiny=nonempty&~keep
        def subset(m):
            if not m.any():return None
            return dict(n=int(m.sum()),mass_mean=[float(v[m].mean()) for v in (b,p,r)],
                        fraction_200_below_100=float((r[m]<p[m]).mean()))
        fixed[str(a)]=dict(empty=int((~nonempty).sum()),nonempty=subset(nonempty),small_denominator_count=int(tiny.sum()),
                           small_denominator=subset(tiny),retention={str(k):describe(v[keep]/b[keep]) for k,v in zip((0,100,200),(b,p,r))},
                           ratio_of_mean_masses=[float(v[nonempty].sum()/b[nonempty].sum()) for v in (b,p,r)],
                           delta_200_minus_100=float((r[nonempty]-p[nonempty]).mean()),
                           paired_ci95=paired_ci(r-p,nonempty))
    m=x['n100']>0
    overlap=dict(per_position_token_retention=describe(x['intersect_n'][m]/x['n100'][m]),
                 pooled_token_retention=x['intersect_n'].sum()/x['n100'].sum(),
                 pooled_teacher_mass_retention=x['intersect_q'].sum()/x['A100_q'].sum(),
                 fraction_new_at_200=1-x['intersect_n'].sum()/x['n200'].sum())
    dynamic={}
    for k in (100,200):
        m=x[f'n{k}']>0
        cf,cr,cos=[x[f'{key}{k}'] for key in ('cF','cR','cos')]
        def signs(v):return dict(repel=np.mean(v>0),restore=np.mean(v<0),zero=np.mean(v==0))
        l1=2*np.maximum(-cf,0).sum()
        dynamic[str(k)]=dict(nonempty_positions=int(m.sum()),signs_all=signs(cf),signs_nonempty=signs(cf[m]),
                             recovery_l1_sum=l1,original_group_l1_sum=2*cr.sum(),recovery_relative=l1/(2*cr.sum()),
                             cosine_all=describe(cos[np.isfinite(cos)]),cosine_nonempty=describe(cos[m&np.isfinite(cos)]),
                             cosine_undefined=int(np.isnan(cos).sum()))
    result=dict(positions=n,questions=len(qids),initial_max_abs_error=float(x['initial_gradient_error'].max()),
                fixed=fixed,overlap=overlap,dynamic=dynamic,raw_sha256=manifest)
    (HERE/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    lines=['# R-Finite 固定前缀诊断','',f'同一批 {len(qids):,} 道训练题、{n:,} 个生成位置。λ=1，ρ=0.5。',
           '','|固定集合|非空位置|B 平均质量|R@100|R@200|后期下降位置|@200−@100（95% 区间）|',
           '|---|---:|---:|---:|---:|---:|---:|']
    for k,z in fixed.items():
        v=z['nonempty'];ci=z['paired_ci95']
        lines.append(f"|A{k}|{v['n']:,}|"+'|'.join(pct(s) for s in v['mass_mean'])+
                     f"|{pct(v['fraction_200_below_100'])}|{100*z['delta_200_minus_100']:+.3f} [{100*ci[0]:+.3f}, {100*ci[1]:+.3f}] pp|")
    lines+=['',f"A100 的 token 到 A200 保留 {pct(overlap['pooled_token_retention'])}，按原老师质量加权保留 {pct(overlap['pooled_teacher_mass_retention'])}。A200 中 {pct(overlap['fraction_new_at_200'])} 的 token 为新进入。",
            '','|动态集合|继续排斥（非空）|反向恢复（非空）|反向恢复（全体）|恢复 L1 / 原组间 L1|完整梯度平均余弦（非空）|',
            '|---|---:|---:|---:|---:|---:|']
    for k,z in dynamic.items():
        lines.append(f"|@{k}|{pct(z['signs_nonempty']['repel'])}|{pct(z['signs_nonempty']['restore'])}|{pct(z['signs_all']['restore'])}|{pct(z['recovery_relative'])}|{z['cosine_nonempty']['mean']:.5f}|")
    change='均下降' if all(z['paired_ci95'][1]<0 for z in fixed.values()) else '未同时检出下降'
    active='增加' if dynamic['200']['recovery_relative']>dynamic['100']['recovery_relative'] else '未增加'
    lines.extend(['',f'固定两套集合的后期平均质量{change}。集合迁移程度见 token 和老师质量保留率。恢复梯度相对预算从 @100 到 @200 {active}；@100 已反转的位置占比见表。',
                  '这是固定前缀上的事后机制证据。实际训练后的行为及准确率因果效应仍未知。逐位置数据、极小分母、分位数、零梯度计数及两种 L1 总量见 raw/ 和 results.json。'])
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()

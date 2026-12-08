import json
import numpy as np
from common import HERE,LAMBDAS,load_panel,scores,trial

def interval(x,alpha=.05):
    return [float(x[0]),*np.quantile(x[1:],[alpha/2,1-alpha/2]).tolist()]

def analyze(stage):
    root=HERE/stage;base=np.load(root/'baseline.npz')
    _,teacher,ix,near,dyad=load_panel(base['state']);old=base['z']
    rng=np.random.default_rng(42)
    cnt=rng.multinomial(32,[1/32]*32,size=10000)
    d,id=np.unique(np.sort(dyad,1),axis=0,return_inverse=True)
    weights=np.vstack([np.ones(len(d)),cnt[:,d[:,0]]*cnt[:,d[:,1]]])
    def bootpair(v,mask):
        count=np.bincount(id[mask],minlength=len(d))
        sums=np.bincount(id[mask],weights=v[mask],minlength=len(d))
        return (weights@sums)/(weights@count)
    draws=[rng.integers(0,32,(10000,32)) for _ in range(2)]
    info={};tests={};means={};raw={}
    for l in LAMBDAS:
        for s in (.5,1.,2.):
            if not all((root/(trial(f,l,s)+'.npz')).exists() for f in (0,1)):continue
            fold=[]
            for f in (0,1):
                key=trial(f,l,s)
                a=np.load(root/(key+'.npz'))
                q=a['questions'];obj=a['objective'];assert len(np.unique(q))==32
                if (f,'q') in raw:np.testing.assert_array_equal(q,raw[f,'q'])
                raw[f,'q']=q
                objdraw=np.concatenate([obj.sum(0)[None,:],obj[draws[f]].sum(1)])
                m=scores(old,teacher,a['z'].astype(float)-old,ix)
                vals=dict(A=objdraw[:,0],F=objdraw[:,1])
                details={}
                for tier,mask in (('all',np.ones_like(near)),('near',near)):
                    for meas in ('adjusted','contrast','margin','strict','final'):
                        out=bootpair(m[meas],mask)
                        vals[tier+'_'+meas]=out
                    eligible=mask&m['flip_eligible']
                    details[tier+'_strict_flip']=dict(n=int(eligible.sum()),hits=int(m['flip'][eligible].sum()))
                fold.append(vals);info[key]=dict(metrics={k:interval(v) for k,v in vals.items()},norm=float(a['norm']),cosine=float(a['cosine']),**details)
            raw[l,s]=fold
            avg={k:(fold[0][k]+fold[1][k])/2 for k in fold[0]}
            means[str((l,s))]={k:interval(v) for k,v in avg.items()}
    for l in (1.25,1.5,2.):
        b=raw[1.,1.];x=raw[l,1.]
        def agg(y,k):return (y[0][k]+y[1][k])/2
        k='near_adjusted';df=agg(x,k)-agg(b,k)
        ratios={k:float(agg(x,k)[0]/agg(b,k)[0]) if interval(agg(b,k))[1]>0 else None for k in ('A','F','near_adjusted')}
        each=[float(x[f][k][0]-b[f][k][0]) for f in (0,1)]
        marginal=interval(df);family=interval(df,.05/3)
        ok=all(ratios[k] is not None and ratios[k]>=v for k,v in [('A',.95),('F',.9),('near_adjusted',1.2)])
        tests[str(l)]={'ratios':ratios,'fold_differences':each,'paired95':marginal,'simultaneous':family,
                       'pass':bool(ok and min(each)>0 and (marginal if l==1.5 else family)[1]>0)}
    frontier=[]
    for l in LAMBDAS:
        a=np.array([means[str((l,1.))][k][0] for k in ('A','F','near_adjusted')])
        dominated=False
        for j in LAMBDAS:
            b=np.array([means[str((j,1.))][k][0] for k in ('A','F','near_adjusted')])
            dominated|=(b>=a).all() and (b>a).any()
        if not dominated:frontier.append(l)
    return dict(arms=info,mean=means,tests=tests,pareto=frontier)

def finalize():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    results={stage:analyze(stage) for stage in ('base','A25')}
    fig,axs=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
    labels=['Held-out A improvement','Held-out F improvement','Near-tie adjusted MSE reduction']
    lines=['# 正交剩余方向的固定步长干预','','在同一检查点内按题分半，从同一参数独立出发。A-original 使用全局归一化 A 方向。各率为真实有限步结果，候选主指标为去温度端点 log-odds MSE 的下降量。','',
           '| 检查点 | λ | A 目标改善 | F 目标改善 | 近并列 MSE 下降 | 预登记判定 |','|---|---:|---:|---:|---:|---|']
    for i,(stage,r) in enumerate(results.items()):
        g=json.loads((HERE/stage/'geometry.json').read_text())
        r['geometry']=g
        r['timing']=json.loads((HERE/stage/'timing.json').read_text())
        for l in LAMBDAS:
            v=r['mean'][str((l,1.))]
            t=r['tests'].get(str(l))
            verdict=('通过' if t['pass'] else '未通过') if t else '参照'
            lines.append(f"| {stage} | {l:g} | {v['A'][0]:.6g} | {v['F'][0]:.6g} | {v['near_adjusted'][0]:.6g} | {verdict} |")
        for j,k in enumerate(('A','F','near_adjusted')):
            ax=axs[i,j]
            y=[r['mean'][str((l,1.))][k][0] for l in LAMBDAS]
            ax.plot(LAMBDAS,y,'o-',label='Finite step')
            if j<2:
                from common import S0
                yp=[S0*np.mean([f['slope'][str(l)][k] for f in g['folds']]) for l in LAMBDAS]
                ax.plot(LAMBDAS,yp,'x--',label='First order')
            elif stage=='base':
                from common import trial
                pr=json.loads((HERE/'base_precheck.json').read_text())['predicted_endpoint_mse_slope_times_s0']
                ax.plot(LAMBDAS,[np.mean([pr[trial(f,l,1)]['near'] for f in (0,1)]) for l in LAMBDAS],'x--',label='First order')
            ax.set_title(stage+' / '+labels[j]);ax.set_xlabel('Residual multiplier');ax.legend()
    fig.savefig(HERE/'response.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4),constrained_layout=True)
    for ax,(stage,r) in zip(axes,results.items()):
        for l in LAMBDAS:
            v=r['mean'][str((l,1.))];x,y=v['A'][0],v['near_adjusted'][0]
            ax.scatter(x,y,c='tab:blue' if l in r['pareto'] else 'grey');ax.annotate(str(l),(x,y))
        ax.set(xlabel='A objective improvement',ylabel='Near-tie MSE reduction',title=stage)
    fig.savefig(HERE/'pareto.png',dpi=160);plt.close(fig)
    (HERE/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    lines+=['','蓝色标出同时考虑 A、F 与细粒度指标的非支配倍率。逐折估计、区间、步长扫描及原始分数分别见 results.json 与各检查点目录。','',
            '![倍率响应](response.png)','![Pareto](pareto.png)','',
            '每个检查点仅一个冻结批次。两折共享同一行为面板，按题重采样的区间条件于已有源梯度。基底间补角不标记知识类别，检查点差异混合了学生和 on-policy 分布的变化。本轮仅做冻结干预。']
    lines += [
        '', '## 预登记主比较与停止决定', '',
        '在参考位移 s₀ 下，两个检查点的原始 A 方向均使近并列候选的去温度 MSE 增大。'
        'λ=1.5 在两折均减轻了误差增幅，但平均 MSE 仍高于更新前。'
        '协议要求基线改善的区间下界大于零，才计算 120% 的相对改善门槛。',
        '', '| 检查点 | A 改善保留 | F 改善保留 | 相对 λ=1 的 MSE 下降量差（题级配对 95% 区间） |',
        '|---|---:|---:|---:|',
    ]
    for stage, result in results.items():
        test = result['tests']['1.5']
        delta, lower, upper = test['paired95']
        ratios = test['ratios']
        lines.append(f"| {stage} | {ratios['A']:.2%} | {ratios['F']:.2%} | {delta:+.5f} [{lower:+.5f}, {upper:+.5f}] |")
    lines += [
        '', '两个检查点均无倍率通过全部门槛，本轮停止全局 Q 放大路线，不启动后续方向预算训练。'
        '两个检查点的五个倍率在 A、F、近并列 MSE 三项指标上都属于非支配点；Pareto 图显示这些点的二维投影。'
        '随着 λ 增大，F 目标改善逐步减少，因而前沿本身无法选出同时改善所有指标的倍率。',
        '', '## 步长对照', '',
        '以下是对独立面板实际重新前向所得的近并列 MSE 下降量。正值表示优于更新前。'
        '两种方向在每一列使用相同实际参数位移预算。', '',
        '| 检查点 | λ | 0.5 s₀ | s₀ | 2 s₀ |', '|---|---:|---:|---:|---:|',
    ]
    for stage, result in results.items():
        for lam in (1., 1.5):
            values = [result['mean'][str((lam, scale))]['near_adjusted'][0] for scale in (.5, 1., 2.)]
            lines.append(f"| {stage} | {lam:g} | " + ' | '.join(f'{v:+.5f}' for v in values) + ' |')
    lines += [
        '', 'Base 在半步长下两种方向均改善，λ=1.5 的点估计高 0.01334。A@25 在三个已测步长下均未取得正改善。'
        '半步长结果属于预设敏感性对照，正式推进判据固定在 s₀。', '',
        '每个检查点包含 18 次独立有限步干预，两折各评价 32 道留出题。候选面板共 3,748 对，其中 1,210 对近并列。'
        '36 个分片的实际位移范数相对目标的最大偏差小于 0.00024%，实际与预定位移方向余弦均大于 0.999997。'
        '复算可在本目录执行 `OPENBLAS_NUM_THREADS=1 python budget_results.py`，使用同仓库历史候选面板。'
    ]
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':finalize()

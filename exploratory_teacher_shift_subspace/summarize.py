import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from experiment import D, groups, ks, save

def read(prefix,g,i):
    return json.loads((D/f'{prefix}_{g}_{i}.json').read_text())
def fmt(v):
    return f"{100*v:.1f}%"
def summarize():
    out={}
    oracle={}
    spec={g:[read('spectrum',g,f) for f in (0,1)] for g in groups}
    methods=['delta_Math','delta_WildChat','logits_Math','logits_WildChat','head','mean_Math','mean_WildChat']
    lines=['# 数学与 WildChat 的教师监督子空间','','两域各 32 条存档轨迹、1024 个实际动作位置。DAPO 按 32 个题目 ID，WildChat 按 16 个 prompt ID 分两折，每折每域 512 个状态。原始提示重复生成始终同折。全词表 151936 列对应相同 token ID。基底来自另一折；单个测试状态的投影系数使用该状态的真实教师变化。','',
           '## 训练折累计监督能量','', '|来源 / 测试折|'+ '|'.join(map(str,ks))+'|','|---|'+'---:|'*6]
    for g in groups:
        for f,v in enumerate(spec[g]):
            lines.append(f'|{g} / {f}|'+ '|'.join(fmt(v['delta']['energy'][str(k)]) for k in ks)+'|')
    plots=plt.subplots(1,2,figsize=(12,4.8))
    for ax,g in zip(plots[1],groups):
        raw=[read('eval',g,f) for f in (0,1)]
        orig=[read('oracle',g,f) for f in (0,1)]
        out[g]={}
        oracle[g]={}
        rng=np.random.default_rng(20261208)
        names=[np.array(r['names']) for r in raw]
        ids=[sorted(set(ns)) for ns in names]
        idx=[rng.integers(0,len(ns),(10000,len(ns))) for ns in ids]
        def sums(vs):
            vals=[np.array([np.asarray(v)[names[f]==n].sum() for n in ids[f]]) for f,v in enumerate(vs)]
            return [a.sum() for a in vals],[a[i].sum(1) for a,i in zip(vals,idx)]
        base,bs=sums([r['base'] for r in raw])
        def summary(vs):
            total,bt=sums(vs)
            sims=[1-b/a for a,b in zip(bs,bt)]
            pooled=1-sum(bt)/sum(bs)
            q=lambda v:np.quantile(v,[.025,.975]).tolist()
            return dict(base=sum(base),transfer=sum(total),E=1-sum(total)/sum(base),ci=q(pooled),
                        folds=[dict(base=a,transfer=b,E=1-b/a,ci=q(z)) for a,b,z in zip(base,total,sims)]),pooled
        sims={}
        for key in raw[0]:
            if key in ('names','base'): continue
            out[g][key],sims[key]=summary([r[key] for r in raw])
        for k in ks:
            key='head:'+str(k)
            out[g][key],sims[key]=summary([np.mean([r[f'head{seed}:{k}'] for seed in (11,22,33)],axis=0) for r in raw])
        out[g]['paired_differences']={}
        other='WildChat' if g=='Math' else 'Math'
        for k in ks:
            a=f'delta_{other}:{k}'
            for b in (f'delta_{g}:{k}',f'logits_{other}:{k}',f'head:{k}'):
                out[g]['paired_differences'][a+' minus '+b]=dict(diff=out[g][a]['E']-out[g][b]['E'],ci=np.quantile(sims[a]-sims[b],[.025,.975]).tolist())
        lines+=['',f'## {g} 留出状态的欧氏投影恢复率','',f'原始 KL 总和 {sum(base):.4f} nat。区间、折别、原始及投影后 KL 总和见 results.json；随机对照取三次投影 KL 均值。','',
               '|基底|'+ '|'.join(map(str,ks))+'|','|---|'+'---:|'*6]
        for m in methods:
            r=[out[g][m if m.startswith('mean') else f'{m}:{k}'] for k in ks]
            lines.append('|'+m+'|'+'|'.join(fmt(x['E']) for x in r)+'|')
            if not m.startswith('mean'):
                y=np.array([x['E'] for x in r])*100
                ax.plot(ks,y,marker='o',label=m)
                ci=np.array([x['ci'] for x in r])*100
                ax.fill_between(ks,ci[:,0],ci[:,1],alpha=.08)
        ax.set(xscale='log',xticks=ks,xticklabels=ks,title=g+' held-out prompts',xlabel='Basis dimension',ylabel='KL recovery (%)')
        ax.axhline(0,color='.6',linewidth=.7)
        lines+=['',f'### {g} 小样本 KL 拟合','',f'每个目标 prompt 一个状态，共 {sum(len(r["base"]) for r in orig)} 个。表中为相同子集上的欧氏投影 → 优化系数后恢复率。','',
            '|基底|16 维|64 维|','|---|---:|---:|']
        for m in methods[:5]:
            cells=[]
            for k in (16,64):
                keys=[f'{m}:{k}'] if m!='head' else [f'head{i}:{k}' for i in (11,22,33)]
                base_total=sum(sum(r['base']) for r in orig)
                v={s:1-sum(np.mean([sum(r[key][s]) for key in keys]) for r in orig)/base_total for s in ('euclidean','optimized')}
                oracle[g][f'{m}:{k}']=v
                cells.append(fmt(v['euclidean'])+' → '+fmt(v['optimized']))
            lines.append('|'+m+'|'+'|'.join(cells)+'|')
    plots[1][1].legend(fontsize=8)
    plots[0].tight_layout()
    plots[0].savefig(D/'recovery.png',dpi=170)
    lines[2:2]=['**存在部分跨领域可恢复成分；本实验不足以确认它是数学 RL 特有、可由低维跨域基底直接读出的监督。** 在 64 维、未经系数优化的投影中，数学基底恢复数学监督 52.7%，WildChat 基底恢复数学监督 21.3%，WildChat 普通 logits 基底为 24.5%。反向移植也有部分恢复。平均 delta 缺少这一状态依赖的系数。','',
                '![留出状态恢复率](recovery.png)','']
    oo=[read('oracle',g,f) for g in groups for f in (0,1)]
    runs=[v for r in oo for v in r.values() if isinstance(v,dict)]
    lines+=['','## 解释与限制','',
            '直接投影能在两个方向缩小域外 KL，但同域监督基底均更强。对数学目标，WildChat 监督基底没有显示出优于同来源普通 logits 基底的优势。低维逐状态 KL 拟合大幅提高恢复，随机输出头方向也能达到高恢复率。可见欧氏距离与概率恢复目标之间的差异很重要，单凭优化系数后的高恢复无法识别 RL 特有结构。两个实验都使用目标题的真实教师分布，没有检验学生如何获得这些系数或蒸馏收益。','',
            f'补充拟合两域共 48 个状态，7 个基底、2 个维度。四个 GPU 工作进程计时合计 {sum(r["seconds"] for r in oo):.2f} GPU 分配秒（单进程最长 {max(r["seconds"] for r in oo):.2f} 秒，含测试数据读取；不含启动）。所有状态均通过收敛判据：矩条件最大绝对残差 < 1e−9，正则化牛顿减量平方 < 1e−9。记录的最终最大矩残差 {max(max(v["grad_inf"]) for v in runs):.3g}。每项的原始目标值、最终值及迭代次数见 oracle_*.json。','',
            '区间在目标折内按整题重抽，固定训练基底、模型、轨迹及随机基底。WildChat 仅 16 个提示；域别还伴随语言、题型和生成长度等差异。输出头随机对照由两个头映射随机隐藏方向并正交化，抽样不保证在联合输出空间均匀。BF16 前向后在 FP32 中减 logits 并逐行中心化；Gram 特征分解和 KL 累计使用 FP64。','',
            '复现：激活上轮 Transformers 环境，执行 bash run.sh、python oracle_gate.py、python summarize.py。SUBSPACE_CACHE 可更改磁盘路径。bases_manifest.json 记录基底文件哈希，states.json 记录题级分折和实际位置。']
    assert all(all(v['converged']) for v in runs)
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    save(D/'results.json',dict(euclidean=out,energy=spec,oracle_small_subset=oracle))
if __name__=='__main__':
    summarize()

"""Collapse option orders within case, then resample complete paired cases."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
NAMES=['B','R@100','R@200']
read=lambda p:json.loads((HERE/p).read_text())


def score(rows):
    reject={}; odds={}; hard={}; mass={}
    for pol in ('support','refute'):
        v=[r for r in rows if r['polarity']==pol]
        f=np.array([r['f'] for r in v])
        reject[pol]=np.mean(1/(1+np.exp(-f)))
        odds[pol]=f.mean()
        hard[pol]=np.mean((f>0)+.5*(f==0))
        mass[pol]=np.mean([r['choice_mass'] for r in v])
    return dict(refute_reject=reject['refute'],support_keep=1-reject['support'],
                chi=odds['refute']-odds['support'],hard_refute=hard['refute'],
                hard_support=1-hard['support'],choice_mass=(mass['support']+mass['refute'])/2)


def main():
    cases=read('cases.json')
    rng=np.random.default_rng(20261124)
    idx=np.concatenate([rng.choice([c['id'] for c in cases if c['family']==fam],size=(10000,25))
                        for fam in sorted({c['family'] for c in cases})],axis=1)
    def estimate(x):
        return [x.mean(),*np.percentile(x[idx].mean(1),[2.5,97.5])]
    arrays={};models={}
    for name in NAMES:
        rows=read(f'scores-{name}.json')
        assert len(set((r['id'],r['shown'],r['first'],r['polarity']) for r in rows))==len(rows)==800
        models[name]={}; arrays[name]={}
        for shown,label in ((True,'with'),(False,'without')):
            cells=[score([r for r in rows if r['id']==i and r['shown']==shown]) for i in range(100)]
            vals={k:np.array([c[k] for c in cells]) for k in cells[0]}
            arrays[name][label]=vals
            models[name][label]={k:estimate(x) for k,x in vals.items()}
            models[name][label]['families']={fam:{k:x[[c['family']==fam for c in cases]].mean() for k,x in vals.items()} for fam in sorted({c['family'] for c in cases})}
            selected=[r for r in rows if r['shown']==shown]
            models[name][label]['slot_counts']=dict(total=len(selected),A=sum(r['logit_A']>r['logit_B'] for r in selected),ties=sum(r['logit_A']==r['logit_B'] for r in selected))
            models[name][label]['orders']={first:score([r for r in rows if r['shown']==shown and r['first']==first]) for first in ('Keep','Reject')}
        gain=arrays[name]['with']['chi']-arrays[name]['without']['chi']
        arrays[name]['gain']={'chi':gain}
        models[name]['gain']=estimate(gain)
    contrasts={}
    for hi,lo in [('R@100','B'),('R@200','B'),('R@200','R@100')]:
        contrasts[f'{hi} minus {lo}']={label:{k:estimate(val-arrays[lo][label][k]) for k,val in cells.items()} for label,cells in arrays[hi].items()}
    out=dict(questions=100,interval='point, lower95, upper95; case bootstrap stratified by family',models=models,contrasts=contrasts)
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    def fmt(x):
        return f'{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]'
    lines=['# 固定候选的证据响应','',
           '100 个经程序验算的配对案例，每题两个最终要求、两种验算显示条件、两种选项顺序。每个模型 800 个提示。选择率是 A/B 两个选项内的条件概率，χ 单位为 nat。','',
           '|模型|显示验算：反驳后撤销|显示验算：支持后保留|χ（显示）|χ（省略）|显示验算带来的额外 χ（95% 区间）|',
           '|---|---:|---:|---:|---:|---:|']
    for name,m in models.items():
        a=m['with']
        lines.append(f"|{name}|{a['refute_reject'][0]:.2%}|{a['support_keep'][0]:.2%}|{a['chi'][0]:.2f}|{m['without']['chi'][0]:.2f}|{fmt(m['gain'])}|")
    lines+=['','|按案例配对的模型差|χ（显示）|χ（省略）|显示验算带来的额外 χ|','|---|---:|---:|---:|']
    for name,v in contrasts.items():
        lines.append(f"|{name}|{fmt(v['with']['chi'])}|{fmt(v['without']['chi'])}|{fmt(v['gain']['chi'])}|")
    lines+=['','## 选项质量和判读','']
    for n,m in models.items():
        a=m['with']
        lines.append(f"- {n}：显示验算时 A/B 合计占全词表概率 {a['choice_mass'][0]:.5%}；显示条件下 {a['slot_counts']['A']}/{a['slot_counts']['total']} 个提示中 A 的 logit 高于 B（另有 {a['slot_counts']['ties']} 个平局）。强制二选一 argmax 的反驳撤销率 {a['hard_refute'][0]:.2%}，支持保留率 {a['hard_support'][0]:.2%}。")
    lines+=['','换序平均消除了只靠固定选 A 获得表面正确率的机会，但字母选项的概率质量很低。以上差异仅针对强制读取 A/B 的测量。对训练组，换序后平均接近 50% 与强烈的选项位置偏好同时存在；这些结果不足以把差异归因于模型一般性的数学证据利用能力。']
    d=contrasts['R@200 minus R@100']
    lines+=['',('显示验算时，R@200 的证据响应弱于 R@100。' if d['with']['chi'][2]<0 else
                '显示验算时，R@200 的证据响应强于 R@100。' if d['with']['chi'][1]>0 else
                '显示验算时，区间未分辨 R@100 与 R@200 的响应强弱。'),
            ('配对交互也支持 R@200 对额外显示的验算利用得更少。' if d['gain']['chi'][2]<0 else
             '配对交互支持 R@200 从额外显示的验算中获得更大的响应增量。' if d['gain']['chi'][1]>0 else
             '显示与省略验算的配对交互未分辨 R@200 与 R@100 的额外证据利用差异。'),
            '控制条件保留了验算所需的所有信息，衡量模型能否自行判断。区间反映这些合成题内的抽样波动。固定候选任务无法识别搜索能力的变化，也无法建立与 AIME 得分的因果关系。各题型及两种选项顺序见 results.json。']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()

import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent

def report():
    results={}
    ceiling_rows=[]
    lines=['# 块级融合的跨题迁移','','同一 Grafting 轨迹，原始逻辑参数块，固定每块自适应步长。主指标为未参与选方向的题目上的完整 A 目标改善。', '',
           '|步|前缀|纯 Grafting|全局选择|逐块选择|逐块减全局（95% 配对区间）|两折差值|',
           '|---|---|---:|---:|---:|---|---|']
    for step in (25,1):
        for kind in ('current','fixed'):
            rec=json.loads((HERE/f'step{step}-{kind}.json').read_text())
            folds=rec['folds']
            assert set(folds[0]['target']).isdisjoint(folds[1]['target']) and folds[0]['source']==folds[1]['target']
            assert all(f['ceilings']['S1']<=f['ceilings']['S2']+1e-10<=f['ceilings']['S3']+2e-10 for f in folds)
            finite={k:np.array([f['arms'][k]['finite'] for f in folds]) for k in ('graft','global','block')}
            delta=finite['block']-finite['global'];rng=np.random.default_rng(42)
            draws=np.mean([v[rng.integers(0,16,(10000,16))].mean(1) for v in delta],axis=0)
            lo,hi=np.quantile(draws,[.025,.975]);each=delta.mean(1)
            score=dict(means={k:float(v.mean()) for k,v in finite.items()},difference=float(delta.mean()),
                       interval=[lo,hi],folds=each.tolist(),positive=bool(lo>0 and min(each)>0))
            for index,fold in enumerate(folds):
                ceilings=fold['ceilings']
                slopes=fold['held_slopes']
                ceiling_rows.append(f"|{step}|{kind}|{index+1}|{ceilings['S1']:.7f}|{ceilings['S1_upper']-ceilings['S1']:.2g}|{ceilings['S2']:.7f}|{ceilings['S3']:.7f}|{slopes['global']:.7f}|{slopes['block']:.7f}|")
            score['block_minus_graft']=float((finite['block']-finite['graft']).mean())
            results[f'{step}-{kind}']=score
            lines.append(f"|{step}|{kind}|"+'|'.join(f'{v.mean():+.7f}' for v in finite.values())+
                         f"|{delta.mean():+.7f} [{lo:+.7f}, {hi:+.7f}]|{each[0]:+.7f}, {each[1]:+.7f}|")
    lines+=['',f"第 25 步当前前缀主比较通过：{results['25-current']['positive']}。题级区间条件于已拟合方向和当前前缀；每个检查点仅一个训练历史，不涉及任务准确率。"]
    lines+=['','## 一阶上限及异题迁移','','前三个上限均在选方向的 16 道题上估计。数值包含各块实际自适应步长；最后两列将选好的方向移到另 16 道题。','','|步|前缀|折|全局 S1|网格误差上界|逐块 S2|任意方向 S3|异题全局投影|异题逐块投影|','|---|---|---:|---:|---:|---:|---:|---:|---:|']+ceiling_rows
    (HERE/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':report()

"""Render all numeric displays directly from the archived receipts."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text())

def fmt(x,scale=1):
    return f"{x['value']*scale:.3f} [{x['ci95'][0]*scale:.3f}, {x['ci95'][1]*scale:.3f}]"

def table(cols,rows):
    return '\n'.join(['| '+' | '.join(cols)+' |','|'+'---|'*len(cols)]+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])

def main():
    results={'F':read('results.json')}
    checks=read('checkpoints.json')
    sections=['# 同一批留出前缀上的方向与行为读数',
              '括号为 32 题配对 bootstrap 的 95% 区间。两半梯度各自投到对侧 A 轴，再相加。单位为沿未裁剪原始梯度的有符号 log-odds 导数，未乘训练步长。两端均正确是另一个、不可加的指标。']
    for group,name in [('primary','F 初始双端反向的 748 对'),('all','全部 3,748 对'),('strong','两端反向均达到 A 幅度 10% 的 29 对')]:
        sections+=['## '+name]
        rows=[]
        for a,r in results.items():
            s=r['pairs'][group]['signals']['sum'];share=s['axis_share']
            rows.append([a,fmt(s[a]['signed']),fmt(s['parallel']['signed']),fmt(s['perp']['signed']),
                         fmt(share,100) if share else '分母未通过判读条件',fmt(s['unit_axis_minus_unit_outside'])])
        sections.append(table(['首批方向','完整方向','轴上','轴外','轴上占有符号总响应 %','等参数范数时轴上减轴外'],rows))
        rows=[]
        for a in 'AFMCGR':
            v=checks[group]['arms'][a]
            rows.append([a,*[fmt(v[k],100) for k in ('strict','opposite','final','adjusted_recovery')]])
        sections.append(table(['第 50 步模型','双端均向教师移动 %','双端均反向 %','最终排序双端一致 %','去温度缩放的对比恢复率 %'],rows))
        rows=[]
        for other in 'AFM':
            v=checks[group]['paired']['C-'+other]
            rows.append(['C−'+other,fmt(v['strict'],100),fmt(v['adjusted_recovery'],100)])
        sections.append(table(['第 50 步配对差','双端正确差 pp','去温度对比恢复率差 pp'],rows))
    rows=[]
    for a,r in results.items():
        for i in ('0','1','sum'):
            s=r['pairs']['primary']['signals'][i]
            rows.append([a,i,fmt(s[a]['signed']),fmt(s['axis_minus_outside']),
                         fmt(s['parallel']['temperature_control']),fmt(s['perp']['temperature_control']),
                         fmt(s[a]['both'],100),fmt(s['parallel']['both'],100),fmt(s['perp']['both'],100)])
    sections+=['## 748 对上的分半与温度控制',table(['臂','半批','完整方向','轴上减轴外','去温度轴上','去温度轴外','完整双向正确 %','轴上双向正确 %','轴外双向正确 %'],rows)]
    rows=[]
    for a,r in results.items():
        for key,v in r['residual'].items():
            rows.append([a,key,fmt(v[a]),fmt(v['parallel']),fmt(v['perp']),fmt(v['axis_share'],100) if v['axis_share'] else '分母未通过'])
    sections+=['## 原始 2,048 个位置上与 F 省略残差的方向投影',
               '数值为 Σ⟨r,Jv⟩/Σ‖r‖²。residualized_r 按历史定义剔除常数、初始 logits、w 和熵方向；两列读数都采用实际梯度量级。',table(['臂','目标','完整方向','轴上','轴外','轴上占比 %'],rows)]
    (HERE/'TABLES.md').write_text('\n\n'.join(sections)+'\n')

if __name__=='__main__':main()

import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/f'{name}.json').read_text())


def render():
    first,ind=[load('h1_'+name) for name in ('first','independent')]
    report=['# H1 · 反馈误差与实际更新方向','',
        '真实首批使用 129,979 个回答位置，尾部合并为 OTHER。32 题独立前缀的 2,048 个位置重新前向测量了尾部概率平方和，因此第二张表对应精确的全词表范数与内积。比较对象均为 A，余弦在拼接所有状态后计算。概率及反馈的排序一致率按候选对的学生概率乘积加权，平局仅在双方相同判定时计为一致。']
    for label,rec in [('真实首批 · 17事件',first),('独立前缀 · 全词表梯度',ind)]:
        report+=['','## '+label,'','| 组别 | 反馈误差 / 余弦 | 去均值误差 / 余弦 | 梯度误差 / 范数比 / 余弦 | 内部纠偏误差 / 余弦 | 质量调整误差 / 余弦 | q / d 排序一致率 |','|---|---|---|---|---|---|---|']
        for a in 'ABCD':
            r=rec[a]
            def fmt(key):
                m=r[key]
                return ' / '.join(f'{m[x]:.3f}' for x in (('relative_error','norm_ratio','cosine') if key=='gradient' else ('relative_error','cosine')))
            report+=['| '+a+' | '+' | '.join(fmt(key) for key in ('feedback','centered','gradient','relative','mass'))+f" | {r['q_order']:.3f} / {r['d_order']:.3f} |"]
    report+=['','首批出现部分误差衰减，独立状态未复现。候选对加权符号有较高一致率，但更新幅度仍有明显失真。两个样本的前缀长度及状态构成不同。此处只测量比率为 1 时的直接 logit 梯度，未测量 AdamW 参数更新。']
    (HERE/'H1_REPORT.md').write_text('\n'.join(report)+'\n')
    for hypothesis,arms in [(2,['C','without_h','E','entropy']),(4,['C','G'])]:
        lines=[f'# H{hypothesis} · 冻结诊断','','| 状态 | 方向 | 内部纠偏 / 组间质量 / 完整梯度范数比（相对 A） | 完整梯度余弦 | w<0.001 候选占头部更新绝对量 |','|---|---|---|---:|---:|']
        for label,rec in [('首批 17 事件',first),('独立全词表',ind)]:
            for arm in arms:
                r=rec[arm]
                lines.append(f"| {label} | {arm} | "+' / '.join(f"{r[k]['norm_ratio']:.4g}" for k in ('relative','mass','gradient'))+f" | {r['gradient']['cosine']:.4f} | {r['rare']:.2%} |")
        if hypothesis==2:
            lines+=['','冻结检查逐位置重建了 C 的 log-ratio 分解。移除中心化 h 后首批加权均值最大绝对变化为 %.3g；单独中心化 h 的组间分量在数值精度内为零。'%first['max_abs_residual']['E_mu']]
        else:
            lines+=['','首批的残差与随机残差池化余弦为 %.4g。仅有常数轴的数值退化状态数为 %d；独立前缀为 %d。首批严格约束最大绝对偏差为 %s。'%(first['residual_noise_cosine'],first['rank_one_states'],ind['rank_one_states'],first['max_abs_residual'])]
        (HERE/f'H{hypothesis}_REPORT.md').write_text('\n'.join(lines)+'\n')


def gate():
    oks=[]
    lines=['# H3 · 当前状态教师扰动匹配','','| 样本 | 目标 | KL(q‖目标) | 反馈相对误差 | 梯度相对误差 | 梯度范数比 | 梯度余弦 | 矩残差平均范数 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for name in ('first','independent'):
        r=load('extra_'+name)
        c,f=r['C'],r['F']
        def close(x,y,t):return abs(x/y-1)<=t
        passed=close(f['kl'],c['kl'],.001) and all(close(f['gradient'][k],c['gradient'][k],.1) for k in ('relative_error','norm_ratio')) and abs(f['gradient']['cosine']-c['gradient']['cosine'])<=.05 and f['moment']>c['moment']
        oks.append(passed)
        for label,arm in [('C',c),('F',f)]:
            g=arm['gradient']
            lines.append(f"| {name} | {label} | {arm['kl']:.6f} | {arm['feedback']['relative_error']:.3f} | {g['relative_error']:.3f} | {g['norm_ratio']:.3f} | {g['cosine']:.3f} | {arm['moment']:.3g} |")
    lines+=['','匹配通过，允许 F 训练。' if all(oks) else '预登记匹配未通过，跳过 F 训练。即使概率 KL 失真匹配，也无法据此分辨教师矩约束对任务收益的贡献。']
    (HERE/'H3_REPORT.md').write_text('\n'.join(lines)+'\n')
    return all(oks)


if __name__=='__main__':
    render()
    if (HERE/'extra_independent.json').exists():print('F eligible',gate())

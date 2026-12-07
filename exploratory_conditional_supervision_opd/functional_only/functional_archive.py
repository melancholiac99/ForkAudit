import json
import shutil
from pathlib import Path
from launch import HERE, ROOT


def read(path):
    return json.loads(path.read_text())


def archive():
    res=read(HERE/'results.json')
    from freeze_receipt import archive_frozen
    frozen=archive_frozen()
    lines=['# Functional-only OPD','',
           'A 和 Functional-only 的首批与中期冻结对比使用相同输入、候选、教师打分和原生归约。聚合误差测于梯度裁剪前。','',
           '|检查点|位置数|删除的相对更新能量|首选一致|首选冲突|聚合参数梯度相对误差|',
           '|---|---:|---:|---:|---:|---:|']
    for stage,row in frozen.items():
        strata=row['local']['strata']
        cells='|'.join(f"{strata[k]['removed_fraction']:.2%}" for k in ('all','agree','conflict'))
        lines.append(f"|{stage}|{row['batch']['states']}|{cells}|{row['gradient']['relative_error']:.2%}|")
    lines+=['','|模型|AIME24|AIME25|AIME Macro|MATH500|','|---|---:|---:|---:|---:|']
    for arm in ('Base','A','Functional-only'):
        lines.append('|'+arm+'|'+'|'.join(f"{res[t][arm]['accuracy']:.2%}" for t in ('aime24','aime25','macro','math500'))+'|')
    for task in ('macro','math500'):
        for key,(point,lo,hi) in res[task]['paired_pp'].items():
            lines+=['',f'{task} 的 {key} 为 {point:+.2f} pp，配对 95% 区间 [{lo:+.2f}, {hi:+.2f}]。']
    q=res['macro']['paired_pp']['retention_contrast']
    lines+=['','主要终点的 70% 收益保留判据'+('得到支持。' if q[1]>0 else '未达到，区间位于零以下。' if q[2]<0 else '尚无法分辨，配对区间跨零。'),
            '', '收益以同题 Base 为参照。区间只覆盖题目抽样。离线预算回切、均长和缺答率见 results.json。删除残差也可能改变更新强度。']
    for stage in ('smoke','formal'):
        dst=HERE/'logs'/stage
        dst.mkdir(exist_ok=True,parents=True)
        for name in ('argv.json','driver.jsonl','feedback.jsonl','verified.json'):
            shutil.copy2(ROOT/stage/name,dst/name)
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')

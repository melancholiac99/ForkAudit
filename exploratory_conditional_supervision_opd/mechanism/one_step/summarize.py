import hashlib
import itertools
import json
import math
from pathlib import Path

from run import HERE,RUN


def main():
    rows=[json.loads(l) for l in (RUN/'gram.jsonl').read_text().splitlines()]
    arms=[r['arm'] for r in rows]
    assert arms==['A','C','G','E']
    assert len({json.dumps(r['adam'],sort_keys=True) for r in rows})==1
    assert len((RUN/'training_log.jsonl').read_text().splitlines())==1
    out=dict(batch=json.loads((RUN/'batch.json').read_text()),adam=rows[0]['adam'],
             grad_clip=rows[0]['grad_clip'],raw=rows,levels={})
    for level in ('logit','gradient','update'):
        gram={r['arm']:r['gram'][level] for r in rows}
        norms={a:math.sqrt(gram[a][a]) for a in arms}
        pairs={}
        for a,b in itertools.combinations(arms,2):
            dot=gram[b][a]
            sim=dot/(norms[a]*norms[b])
            assert abs(sim)<=1+1e-11
            err=math.sqrt(max(0,gram[a][a]+gram[b][b]-2*dot))/norms[a]
            pairs[f'{b}_vs_{a}']=dict(cosine=sim,relative_error=err,norm_ratio=norms[b]/norms[a])
        out['levels'][level]=dict(norms=norms,pairs=pairs)
    inputs=[RUN/'argv.json',RUN/'backend/verl/workers/actor/dp_actor.py',RUN/'backend/verl/workers/fsdp_workers.py',
            RUN/'backend/verl/trainer/ppo/core_algos.py',RUN/'backend/verl/trainer/ppo/ray_trainer.py',
            RUN/'backend/selfrl_chunked_head.py',RUN/'backend/directions.py',RUN/'backend/objective.py',
            RUN/'backend/replay.py',RUN/'backend/measure.py']
    out['sha256']={str(p.relative_to(RUN)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    lines=['# A、C、G、E 的共同首批单步诊断','',
           f"四组在相同的 {out['batch']['trajectories']} 条回答、{out['batch']['states']:,} 个有效位置上，分别从初始学生和空 AdamW 状态执行一步。冻结教师只对这批回答打分一次。",'',
           '|比较（右侧为参照）|Logit 余弦 / 相对误差|参数梯度余弦 / 相对误差|实际更新余弦 / 相对误差|',
           '|---|---:|---:|---:|']
    for a,b in itertools.combinations(arms,2):
        cells=[f'{b} 相对 {a}']
        for level in ('logit','gradient','update'):
            pair=out['levels'][level]['pairs'][f'{b}_vs_{a}']
            cells.append(f"{pair['cosine']:.4f} / {pair['relative_error']:.4f}")
        lines.append('|'+'|'.join(cells)+'|')
    lines+=['','|组|Logit 梯度 L2|裁剪前参数梯度 L2|实际参数更新 L2|','|---|---:|---:|---:|']
    for arm in arms:
        lines.append('|'+arm+'|'+'|'.join(f"{out['levels'][k]['norms'][arm]:.7g}" for k in ('logit','gradient','update'))+'|')
    lines+=['','相对误差的分母是参照组的 L2 范数。Logit 梯度包含原生动态微批归约、分布式平均和完整词表长尾；尾部内积由同一学生分布的尾部概率平方和得到。参数梯度在 FSDP 聚合后、裁剪前读取。更新向量逐坐标读取 AdamW 步后 FP32 权重减去步前权重，再对分片的内积求和。每次恢复模型分片，清空优化器矩，固定学习率和前向随机状态。各组逐卡验证微批输入次序相同。','',
           '本实验只测量首步方向与幅度。已有动量的后续步骤及不同 on-policy 轨迹可能呈现其他关系。这里未检验优化器对任务准确率的因果作用。']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()

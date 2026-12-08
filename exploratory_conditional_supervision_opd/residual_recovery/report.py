import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def fmt(cell, scale=100):
    point = cell['value'] * scale
    lo, hi = [scale*x for x in cell['ci95']]
    return f'{point:.2f} [{lo:.2f}, {hi:.2f}]'


def render():
    data=json.loads((HERE/'results.json').read_text())
    s=data['fp32']
    lines=['# 删除教师残差后，候选偏好会出现在学生行为中吗？', '',
           'F 在 32 道留出题上都缩小了与教师的温度控制后候选偏好误差。整体恢复率为 41.32%，完整 OPD（A）为 48.64%，只保留平均反馈（M）为 12.91%。F 复现了 A 在这个行为读数上 84.95% 的改善，题级配对 95% 区间为 [82.62%, 87.23%]。', '',
           '## 固定前缀行为', '',
           '32 道留出 DAPO 题，每道取一条 Base 轨迹最初的 64 个 next-token 状态，共 2,048 个位置。八个模型看到相同的输入 token。各位置使用历史 BF16 Base 的同一组 Top-16 候选 ID，主分析以 FP32 前向打分。每一状态用 Base 的条件概率加权，分别去掉教师与各模型相对 Base 的变化中可以由常数平移和 Base logits 线性缩放解释的部分。恢复率等于 1 减去剩余平方误差之和与原教师信号平方能量之和的比值。', '',
           '|模型|温度控制后的恢复率 % [95% CI]|对教师方向的回归系数|全部候选对排序净改善 pp|Base 概率相近候选对排序净改善 pp|',
           '|---|---:|---:|---:|---:|']
    for arm,x in s['arms'].items():
        lines.append('|'+ '|'.join([arm,fmt(x['recovery']),f"{x['slope']['value']:.3f}",fmt(x['rank_net']),fmt(x['close_net'])])+'|')
    lines+=['', '主比较使用同一套 10,000 次题级重采样，种子 20261124。区间反映题目抽样的不确定性。', '',
            '|配对比较|恢复率差 pp [95% CI]|','|---|---:|']
    for pair,x in s['comparisons'].items():
        lines.append(f"|{pair}|{fmt(x['recovery'])}|")
    lines+=['','共 245,760 对具有非并列教师排序的候选。按预先固定的 Base 对数概率差绝对值 ≤ log(1.25)，其中 16,878 对属于相近候选。净改善为从 Base 到训练模型时，与教师排序的一致率变化；并列计半。', '',
            '## 与原始监督残差直接配对', '',
            '按原版 functional.py 和完整词表 log-prob 计算 A 的 advantage 残差 r。下表为所有状态内积之和除以残差平方能量之和，单位依赖 advantage 和 logit 的尺度。严格控制列进一步从 r 去掉常数、Base logits、学生条件概率和条件熵梯度张成的空间，保留约 74.84% 的原始残差能量。两种投影分别使用原分解的欧氏度量和主行为指标的 Base 概率加权度量，回答互补的问题。', '',
            '|模型|原始 r 斜率 [95% CI]|严格控制后斜率 [95% CI]|BF16 主恢复率 %|','|---|---:|---:|---:|']
    for arm,x in s['arms'].items():
        lines.append(f"|{arm}|{fmt(x['raw_slope'],1)}|{fmt(x['strict_slope'],1)}|{data['bf16']['arms'][arm]['recovery']['value']:.2%}|")
    f=s['arms']['F']
    lines+=['', f"相对 A 的方向斜率，F 在原始残差上达到 {fmt(f['raw_slope_over_A'])}%，严格控制后为 {fmt(f['strict_slope_over_A'])}%。方向斜率与主指标的平方误差改善比例分开计算。",
            '', '## 判读', '',
            'F 同时表现出正的残差方向配对、实际误差下降，以及在 Base 原本难以区分的候选间更接近教师的排序。它比 M 恢复得多，也比 A 恢复得少。R、C、G 在共同的教师行为指标上都接近 A。C/G 的训练干预不同，本表不能回答这两组是否学回各自训练时失真的具体分量。', '',
            'F 删除的是其每个训练状态上相对当时学生计算的残差。本探针评估的是未参与训练的固定状态、相对初始 Base 的候选偏好。因此观测支持间接泛化到未显式指定的候选偏好。标量仍能携带教师信息。探针无法把该行为归因于跨位置补偿、同位置网络映射或后续 on-policy 状态变化，亦无法量化其对任务得分的贡献。结论限于单训练种子、早期推理前缀及固定 Top-16。', '',
            '## 复现和数据', '',
            '在归档环境运行 bash run.sh 进行前向评分，再用同一环境运行 analyze.py、verify.py 和 report.py。test_recovery.py 检查仿射控制、原始残差与行为度量的关系以及排名并列处理。每个 NPZ 包含题号、固定 token ID、两种精度的候选 logits 和全词表对数归一化常数。per_prompt.json 保存每题可加总的分子分母；results.json 包含所有预登记区间和模型比较；manifest.json 记录检查点、哈希与历史 BF16 探针复核。']
    manifest=json.loads((HERE/'manifest.json').read_text())
    diff=max(manifest['historical_BF16_absolute_difference'].values())
    lines+=['',f'复查 12 项历史 BF16 margin 与熵变化均值，最大绝对差为 {diff:.3g}。C/G/F/R/M 的导出权重与历史 SHA-256 回执逐项一致。']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    render()

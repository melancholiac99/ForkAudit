"""Render the addendum from the verified paired grades."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def effect(x):
    return f"{100*x['difference']:+.2f} [{100*x['ci'][0]:+.2f}, {100*x['ci'][1]:+.2f}]"


def main():
    obj = json.loads((HERE/'results.json').read_text())
    n = obj['n']
    stats = obj['stats']
    pairs = obj['contrasts']
    lines = [
        '# 跨词表 OPD 的 8192 token 追加评测', '',
        'Qwen3-8B → Phi-3.5-mini-instruct。沿用相同的 468 道 MATH500 留出题、训练种子 42 和第 50 步检查点。四组共 1872 条原输出，其中 271 条因达到 2048 token 上限而触发续写，1601 条正常停止输出原样保留。每条续写从原提示和完整的 2048 个输出 token 出发，使用同一策略贪心解码，最多新增 6144 个 token。', '',
        '| 组别 | 2048 正确 | 8192 正确 | 8192 准确率 | 新答对 / 原对变错 | 8192 平均长度 | 8192 触顶 | 8192 无可提取答案 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for arm, s in stats.items():
        short, long, delta = s['short'], s['long'], s['long_minus_short']
        lines.append(f"| {arm} | {short['correct']} | {long['correct']} | {long['correct']/n:.2%} | "
                     f"{delta['wins']} / {delta['losses']} | {long['average_length']:.1f} | {long['capped']} | {long['missing']} |")
    lines += ['', '| 比较 | 2048 差值 [95% 区间]，百分点 | 8192 差值 [95% 区间]，百分点 | 8192 多答对 / 少答对 |',
              '|---|---:|---:|---:|']
    for pair, vals in pairs.items():
        long = vals['long']
        lines.append(f"| {pair} | {effect(vals['short'])} | {effect(long)} | {long['wins']} / {long['losses']} |")
    bpm = pairs['BPM-Base']['long']
    mb = pairs['Mass-BPM']['long']
    bpm_summary = 'BPM 相对 Base 的题级区间下界超过 0。' if bpm['ci'][0]>0 else 'BPM 相对 Base 的题级区间包含零。' if bpm['ci'][1]>=0 else 'BPM 相对 Base 的区间全部低于零。'
    mass_summary = 'Mass 相对 BPM 的区间下界高于 −2 个百分点。' if mb['ci'][0]>-.02 else 'Mass 相对 BPM 的区间下界未超过 −2 个百分点。'
    lines += ['', bpm_summary + mass_summary,
              '', '两种预算使用相同训练种子、相同问题及同一组 10,000 次按题配对 bootstrap 重抽样，区间仅量化题目抽样的不确定性。8192 是阅读短预算结果后确定的追加预算。原实验的非劣效判据仍在 2048 结果上解释。这里测量的是给定已记录前缀的继续作答表现；采用另一硬件或重新从提示生成全部答案可能产生不同的贪心轨迹。',
              '', '在一张 A100-SXM4-40GB 上按 Base、BPM、Mass、Strict 顺序运行。对每个训练检查点逐张量从 Base 和归档 XOR 恢复 BF16 权重，校验归档 SHA-256、原评测键内 16 位策略哈希和推理引擎实际加载的参数。复算全部短预算判分并与归档一致，再用相同的 math-verify 0.8.0 判分器判读完整拼接后的输出。',
              '', '首次运行在 Strict 已保存 96/111 条时退出，原日志未记录退出原因。恢复时复用已落盘的 256 条续写，只生成 Strict 剩余的 15 条，随后重新判分四组。',
              '', '复现时先按父目录说明准备原始生成、数据和检查点，再运行 bash run.sh。它先完成或恢复单卡续写，成功后对四组判分并生成报告。GPU_PYTHON 和 GRADER_PYTHON 可指定推理和历史判分环境，BPM_SCRATCH 可指定有 8 GB 空间的临时目录。',
              '', '[原始固定报告](https://github.com/melancholiac99/ForkAudit/blob/'+obj['original_commit']+'/exploratory_conditional_supervision_opd/bpm_mass/REPORT.md) · [追加协议](DECISIONS.md) · [逐题结果](questions.jsonl.gz) · [统计和校验值](results.json)']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()

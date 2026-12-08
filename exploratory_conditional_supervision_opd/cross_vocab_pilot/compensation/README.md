# 跨词表错位偏好的一步补偿诊断

在本目录运行，使用仓库根目录的 .runtime/venvs/verl-agent-20bd331b/bin/python。所需历史模型和归档由 design_manifest.json 标明。数据盘临时目录为 /mnt/data4/ForkAudit/cross-vocab-pilot/compensation-step。

1. design.py 重建四条 DAPO 轨迹的最小共同边界单元，生成不看分数的 32 题 MATH500 错位候选面板。
2. verify.py 使用最终对话 token 路径逐项核验跨词表文本和共同边界。score_step.py --device cpu 产生固定教师路径分数及两候选对数概率差。也可指定空闲设备。
3. run_step.py --device auto 从同一冻结 Base 构造三个真实全参数首步，测量原步幅及等位移范数的行为。需要为两个 FP32 梯度暂存约 14.3 GB 十进制磁盘空间。
4. analyze.py 重算题级差值、按题配对区间和单一温度校正读数。roles.py 读取相同更新在既有分子／分母反向上下文探针上的等范数结果。report.py 生成报告。python -m unittest -v test_step 校验原子分片、共享前缀评分和 AdamW 首步公式。

pairs.json 包含每对候选文本、起始字符位置、教师、Base 及各更新后的 log-odds，方向为已生成文本相对另一个候选。training_scores.json 包含实际使用的教师分数、Base 分数和监督单元索引。全部参数位移只在内存中应用，源模型只读。按题 bootstrap 的区间固定了更新批和种子。

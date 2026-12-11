# 固定前缀单步方向回放

使用这次 7168 实验的共同 Qwen3-1.7B Base，以及两条训练路径第 10、25、50 步的 FP32 权重和 AdamW 状态。第 1 次更新从共同 Base 和零动量开始。各存档中独立计算同一折的完整 A 梯度，两种更新共享该梯度以及起点的第一、第二矩。

梯度以源折总回答 token 数归一化并裁剪到全局 L2 范数 1。AdamW 使用自适应方向。Grafting 用更新后一阶矩的方向，逐逻辑张量匹配 AdamW 的自适应范数，再施加相同的学习率和权重衰减。共享 embedding 与输出头只计一次。用四卡 FSDP 的实际保存顺序和分片形状读出动量。留出重算的权重和矩阵乘法使用 FP32，裁剪目标归约使用 FP64。

从仓库已有的 Qwen3 首步回放复用模型加载、全词表归一化、完整 A 目标和题级配对汇总函数。根因分析仍须结合 AIME 和固定前缀的长程测量。该回放测的是冻结目标上的局部效果。检查点、原始固定前缀和离线权重保存在实验服务器。

在当前服务器，生成布局的命令为

```bash
python fsdp_layout.py /root/data/forkaudit/assets/models/Qwen3-1.7B-boot layout.json
```

可用 `python prepare-models.py <run-dir>` 在 NVMe 预读权重。评测结束后，`bash run.sh <run-dir>` 运行四卡回放，`python summarize.py` 验证输入和折覆盖并生成报告。

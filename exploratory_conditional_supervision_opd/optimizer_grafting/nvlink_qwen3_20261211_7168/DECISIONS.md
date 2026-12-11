# Qwen3 7,168-token 对照

两组从 Qwen/Qwen3-1.7B 的同一固定修订起跑，各做 10 次完整 A 更新。教师为相同的 Qwen3-4B-RL-Math 修订。采用原 DAPO 顺序、种子 42、64 道题每题 1 条、温度 1、学习率 1e-6、全局裁剪 1、非思考模板、学生 Top16 和原有监督及优化器定义。7,168 是 Vanishing Learning Signals 的 Qwen3 数学配置和 Rethinking OPD 主脚本的回答预算。每题 1 条沿用前者及本机 2,048 对照。

训练响应上限设为 7,168，上下文为 1,024 + 7,168。Actor 和 log-prob 的每卡 token packing 上限随上下文提高到 8,192，以容纳单个最长序列。两组使用同一四卡 FSDP、vLLM CUDA Graph 和运行参数。先验证两步 Grafting，包括权重同步及保存，再分别从 Base 做正式更新。

第 10 步的长预算 AIME 沿用本机 2,048 对照的 AIME24/25 各 30 题、每题 12 次、38,912 token 上限、温度 0.7、top-p 0.95 和非思考模板。第 10 步训练状态来自各组 FSDP 分片。AIME 生成使用 BF16 导出。固定前缀 loss 使用相同的 32 题和 Base 续写 token，保留 FP32 检查点权重，matmul 使用 TF32 加速，并报告 Base Top16 裁剪蒸馏 loss 及 Base 续写 NLL。两种长度的优化器差异均按题配对比较。

[Vanishing Learning Signals](https://arxiv.org/html/2610.11247v1) · [Rethinking OPD 启动脚本](https://github.com/Thinking-Space/Rethinking-OPD/blob/main/on_policy_distillation.sh)


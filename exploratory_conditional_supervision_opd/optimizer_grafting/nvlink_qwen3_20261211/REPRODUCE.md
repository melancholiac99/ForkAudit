# 复跑四卡完整 A 对照

检出 `forkaudit-commit.txt` 中的 ForkAudit 提交，从仓库根目录应用 `launcher.patch`。历史 veRL 后端使用 `verl-reference-commit.txt` 中的 leizhao7/opd-learning-signals 提交。模型使用报告中的固定修订。以 `sources.txt` 校验两个 parquet 的 SHA-256。按依赖清单配置 CUDA 12.8 的 PyTorch 和对应的 FlashAttention 2.8.3 wheel。

先设定 Python 解释器、历史后端、学生、教师、训练数据、验证数据及新运行目录的绝对路径。然后从训练入口所在目录执行下列命令。新运行目录在开始前应为空。

```bash
git apply /path/to/archive/launcher.patch
cd exploratory_conditional_supervision_opd/optimizer_grafting/preflight
export HF_HOME=/path/to/shared/huggingface-cache

"$py" train.py "$reference" "$student" "$teacher" "$data" "$validation" \
  "$run/smoke-graph" --arm graft --steps 2 --gpus 4 \
  --disable-activation-offload --rollout-cuda-graph

for arm in adam graft; do
  "$py" train.py "$reference" "$student" "$teacher" "$data" "$validation" \
    "$run/$arm-10" --arm "$arm" --steps 10 --gpus 4 \
    --disable-activation-offload --rollout-cuda-graph
done
```

原始运行配置、命令参数和逐步优化器回执分列在各次运行目录中。运行 `"$py" -m torch.distributed.run --standalone --nproc-per-node=4 nccl-benchmark.py` 可复测四卡通信。

FlashAttention 官方 wheel SHA-256 为 `f25da18657a87fc83dc1bfb8b7751b82246e9db355510226b674fd437c34b5fb`。

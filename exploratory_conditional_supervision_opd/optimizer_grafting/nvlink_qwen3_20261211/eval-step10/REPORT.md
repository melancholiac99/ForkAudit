# 2048 训练预算的第 10 步独立评测

AdamW 和第一代 Grafting 都从同一个 Qwen3-1.7B Base 训练 10 步。AIME 2024 和 2025 各 30 题，每题独立采样 12 次并计算单次作答准确率。回答预算为 38,912 token，temperature 0.7，top-p 0.95，Qwen3 模板设置 enable_thinking=False。推理使用 BF16 导出权重、vLLM TP=1。95% 区间以题目为配对重采样单位，跨年结果在每年内分别重采样。

| 测试集 | AdamW | Grafting | Grafting − AdamW | 95% 区间 |
| --- | ---: | ---: | ---: | ---: |
| AIME 2024 | 69/360（19.17%） | 156/360（43.33%） | +24.17 pp | [+14.72, +34.17] pp |
| AIME 2025 | 46/360（12.78%） | 107/360（29.72%） | +16.94 pp | [+7.50, +27.50] pp |
| 合并 | 115/720（15.97%） | 263/720（36.53%） | +20.56 pp | [+13.75, +27.78] pp |

AdamW 与 Grafting 的平均回答长度分别为 4,602 和 15,864 token，达到评测上限的回答分别为 13/720 和 24/720。

固定前缀取自 32 道去重后的 DAPO 题和同一个 Base 生成的续写，共 44,686 个续写 token。两组共享教师及冻结 Base 的 top-16 logits，使用 FP32 导出的检查点和 TF32 矩阵乘法计算完整 A loss。

| 指标 | Base | AdamW | Grafting | Grafting − AdamW（按题配对 95% 区间） |
| --- | ---: | ---: | ---: | ---: |
| 完整 A loss | 0.264848 | 0.237911 | 0.230078 | −0.007833 [−0.009142, −0.006650] |
| Base 续写 NLL | 0.250857 | 0.423958 | 0.490062 | +0.066104 [+0.048602, +0.083253] |

这些结果记录同一训练种子第 10 步的独立评测。Grafting 的完整 A loss 更低，AIME 更准，生成也更长。7168 训练预算对照在本次归档时仍在进行。

[训练报告](../REPORT.md) · [AIME 汇总](aime-results.json) · [固定前缀汇总](fixed-prefix-results.json)

## 复跑

评测脚本使用训练服务器的本地路径。将此目录复制到运行目录后，按 [训练复现说明](../REPRODUCE.md) 准备环境，核对 [输入哈希](inputs.sha256)。AIME 2024 读取训练服务器已有的 `Rethinking-OPD/datasets/test_data/AIME24/test.parquet`，SHA-256 为 `dc3ae15e0236828eb95033a68aab60e19da7ea1afdaad80e26924e5f82d3d96f`。AIME 2025 输入 `aime25.parquet` 保存在本次训练服务器的原评测目录。

使用训练报告中的 veRL 后端，运行 `python -m verl.model_merger merge --backend fsdp --local_dir <arm>/checkpoints/global_step_10/actor --target_dir <eval>/<arm>`，其中 arm 在导出项目中使用 `adam`、`graft`，在训练目录中使用 `adam-10`、`graft-10`。给独立的 veRL 后端副本应用 [FP32 导出补丁](export-fp32.patch)，重复导出到 `adam-fp32` 和 `graft-fp32`。

```bash
bash run-aime.sh
python summarize_aime.py
CUDA_VISIBLE_DEVICES=0 python fixed_prefix.py score
```

模型权重、原始生成分片和 benchmark parquet 保存在服务器。此目录归档了固定输入 token、评测代码、按题统计与汇总。

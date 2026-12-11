# Qwen3 完整 A Grafting 四卡复现

AdamW 和第一代逐张量 Grafting 分别从同一份 Qwen3-1.7B Base 完成 10 步。两份第 10 步检查点各有 13 个必需文件，含四个 rank 的模型、优化器、额外状态和 dataloader 状态。两组第一步的更新前完整 A 读数相同。Grafting 的 10 条优化器回执均记录 310 个逻辑张量，逐张量自适应范数最大相对误差为 8.80e-8。

| 指标 | AdamW | Grafting |
|---|---:|---:|
| 第 2–10 步完整 A 指标均值 | -0.24881 | -0.16581 |
| 第 10 步完整 A 指标 | -0.20466 | -0.14558 |
| 第 2–10 步平均回答 token | 1439 | 1953 |
| 第 2–10 步触及 2048 token 上限比例 | 30.38% | 88.54% |
| 第 10 步触及上限比例 | 51.56% | 93.75% |
| 第 2–10 步平均计算步时 | 26.00 s | 29.57 s |

完整 A 读数为 `critic/advantages/mean_sum_over_k`，取自每次更新前各组自己的 on-policy 回答。Grafting 第 2–10 步全部高于 AdamW，平均差 +0.08300。Grafting 回答同时明显变长且频繁触及上限。这个结果复现了短程训练代理指标的优势。第 10 步的长预算 AIME 和固定前缀结果见 [独立评测报告](eval-step10/REPORT.md)。两个实验臂停在第 10 步，保留了各自的续跑状态。

四张 NVIDIA A800-SXM4-80GB 两两为 NV8。训练用 NCCL 2.27.3 的 64 MiB 和 256 MiB all-reduce 分别为 0.776 ms 和 2.867 ms。学生与教师用四卡 FSDP，vLLM 在四卡各自生成，TP=1，序列并行大小为 1。单步 eager 冒烟的生成时间为 37.72 s。CUDA Graph 两步验收的生成时间为 15.97 和 16.79 s，并通过权重同步、检查点保存和退出。正式两组均启用 CUDA Graph，关闭 actor activation offload，采用 8 个 CPU worker 过滤长题，复用 vLLM 编译缓存，Ray 与 IPC 使用本地短路径。GPU 实测峰值为 40,884 MiB。

ForkAudit 使用 `credit-grok` 的 `def8ff0297edd06698ab988fecf97403aa856487`，仅检出实验所需文件。veRL 历史后端为 `f541df287e96486cbce10863ca75bdc010fca360`。参数调整记录见 [launcher.patch](launcher.patch)。正式组解析后的配置仅运行名、输出路径和临时路径有差异。

Python 3.12.3、PyTorch 2.8.0+cu128、vLLM 0.11.0、Transformers 4.57.3、FlashAttention 2.8.3、Ray 2.50.0、Triton 3.4.0。驱动 580.65.06，nvcc 12.9。旧机完整依赖快照未随 Git 分支提供，已保存 [本机依赖清单](requirements-installed.txt)。PyArrow 固定到 22.0.0 以兼容历史后端要求的 NumPy 1.26.4。

模型位于 `/root/data/forkaudit/assets/models`。学生修订 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` 复用共享权重，tokenizer 配置单独补齐。教师修订 `05d82d02780d4a6f8295b2909dbbd89e8a8b5aaa` 通过 Hugging Face 镜像下载，ModelScope 同名仓库返回 404。两个模型的权重哈希和各分片索引已核验，词表映射一致。DAPO 和 AIME24 parquet 位于 `/root/data/forkaudit/src/Rethinking-OPD/datasets`，与交接校验和一致。

[逐步指标](matched-metrics.csv) · [AdamW 配置与回执](adam-10/) · [Grafting 配置与回执](graft-10/)

两份正式检查点保存在实验服务器本次运行目录的 `adam-10/checkpoints/global_step_10` 和 `graft-10/checkpoints/global_step_10`。复跑命令见 [REPRODUCE.md](REPRODUCE.md)。

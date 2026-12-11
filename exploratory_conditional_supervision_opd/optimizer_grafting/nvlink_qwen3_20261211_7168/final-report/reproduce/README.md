# 评测复现与断点续跑

数据盘运行目录为 `/root/data/forkaudit/runs/qwen3-grafting-gen1-nvlink-7168`。第 10 步检查点位于 `adam-10`、`graft-10`，第 25 和 50 步位于 `adam-50`、`graft-50`。模型导出来源与文件摘要见 [检查点和恢复记录](../checkpoints-and-recovery.json)。

评测程序使用 Python 3.12.3、Torch 2.8.0+cu128、vLLM 0.11.0、Transformers 4.57.3、PyArrow 22.0.0、math-verify 0.9.0。数据盘持久环境的完整安装清单见 [runtime-versions.txt](runtime-versions.txt)。复现时需要可用 CUDA 驱动、GPU 和已挂载的数据盘。持久训练与评测环境中的权重位于实验服务器。

下次开机可使用数据盘上的训练入口。命令、前置条件和示例见 [开机后训练](training-after-reboot.md)，入口与版本记录见 [train-qwen3.sh](train-qwen3.sh)、[训练依赖](training-environment.txt) 和 [训练源码版本](training-source-commit.txt)。

运行时目录应包含以下文件：

- 运行根目录放置本页附件中的队列、权重准备、续跑与汇总脚本。
- `eval-step10` 与各评测目录包含 [evaluator](evaluator/) 中的三个脚本以及该实验原用的 `aime25.parquet`。
- `answer-budget/base-eval` 的 `base` 指向数据盘的 `assets/models/Qwen3-1.7B-boot`。该目录的 10 个模型和分词器文件各自通过 SHA-256 检查，与原评测 Base 逐文件一致。此目录同时使用同一套评测脚本和 AIME 2025 数据。
- `answer-budget` 放置 `answer_budget.py`、`run-analysis.sh` 和同版评分器。

原评测配置使用四个单卡 BF16 worker，每题 12 次采样，seed 为 1001 加当年题目零基索引。temperature 为 0.7，top-p 为 0.95，生成上限为 38,912 token。每道题的 12 个输出全部完成后，逐题暂存文件原子写入。重启时验证题目身份和种子，复用完整题。一个分片内全部题写完后，原子发布该分片。最终汇总核验两年各 30 题、每题 12 条、所有样本 ID、种子、长度和标准答案。

恢复时从运行目录执行 `bash resume-aime-after-reset.sh`。该脚本检查核心依赖与四卡，复用数据盘持久环境，准备评测权重并交给队列。NVMe 上的评测权重可以恢复自数据盘的 `durable-bf16`。如果该副本缺失，准备脚本可由分布式检查点重新导出。此次恢复也验证了把保存的 FP32 权重转换为 BF16 会逐位重现两组第 10 步的既有导出。

队列结束后，`summarize-curve.py` 生成能力曲线和按题配对比较，`compare-budgets.py` 生成两种训练预算的第 10 步比较，`run-analysis.sh` 生成第 10 步首次正确出框回放。将 `run-checkpoint-replay.sh` 与 `answer_budget.py` 同放在 `answer-budget` 下，可回放 7168 的全部训练检查点。最后运行 `python final-report/make_final_report.py <run-directory>` 和绘图脚本。

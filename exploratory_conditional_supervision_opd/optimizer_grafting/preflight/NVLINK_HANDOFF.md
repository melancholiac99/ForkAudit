# Qwen3 完整 A Grafting 实验交接

## 接手目标

在四卡 NVLink 节点上，用 Qwen3-1.7B non-thinking 学生和 Qwen3-4B-RL-Math 教师验证第一代逐张量 Grafting。实验只做完整 A。新机先验收通信和单步真实训练，再让 AdamW 与 Grafting 从同一份原始 Base 各跑 10 步。首步回放只作预检，即使其优势不明显，工程通过后也跑完 10 步。根据两组真实曲线决定是否分别继续至第 50 步。能力加速需要独立解题评测来验证。

## 已完成与可复用结果

- 已完成 64 道 DAPO 题、32/32 交换的冻结首步回放。两折 Grafting 相对 AdamW 的留出目标增量分别为 +0.004823 和 +0.005940，题级配对 95% 区间分别为 [0.003345, 0.006281] 和 [0.004643, 0.007357]。师生 embedding 与输出头均共享权重，逐张量自适应范数最大相对误差为 7.81×10⁻⁸。
- 原四卡和快双卡的单步真实 Grafting 都已通过。FSDP 共核对 310 个逻辑张量，`lm_head.weight` 是 `model.embed_tokens.weight` 的别名。两次冒烟的逐张量最大相对误差分别为 6.48×10⁻⁸ 和 7.02×10⁻⁸。
- 旧机按指令停在双卡 AdamW 第 7 个完整步。日志和优化器回执记录了 1–7 步，Grafting 正式组尚未启动，旧机没有可恢复训练的正式检查点。这 7 步供诊断使用。新机两组均从 Base 起跑。
- 回放可复用，前提是模型修订、训练 parquet 和冻结支持协议一致。标准预检脚本、统计和原报告在同目录。 [复现协议](PROTOCOL.md) · [回放结果](qwen3_replay_results.json) · [旧机诊断报告](REPORT.md)

## 资源与环境

优先挂载或复用数据盘，将权重、Tokenizer、parquet、缓存和运行产物留在数据盘。旧机根目录为 `/mnt/data/forkaudit`，新机可用自己的绝对路径。学生的 non-thinking 模式使用 `Qwen/Qwen3-1.7B` 权重，通过 `enable_thinking=False` 模板关闭 thinking。

| 资源 | 来源与固定版本 | 旧机相对路径 |
| --- | --- | --- |
| 学生及 Tokenizer | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)，`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | `assets/models/Qwen3-1.7B` |
| 教师及 Tokenizer | [Keven16/Qwen3-4B-Non-Thinking-RL-Math-Step500](https://huggingface.co/Keven16/Qwen3-4B-Non-Thinking-RL-Math-Step500/blob/05d82d02780d4a6f8295b2909dbbd89e8a8b5aaa/config.json)，`05d82d02780d4a6f8295b2909dbbd89e8a8b5aaa` | `assets/models/Qwen3-4B-Non-Thinking-RL-Math-Step500` |
| veRL 历史训练后端 | `leizhao7/opd-learning-signals`，`f541df287e96486cbce10863ca75bdc010fca360` | `src/opd-reference-20261205` |
| 数据来源 | [Thinking-Space/Rethinking-OPD](https://github.com/Thinking-Space/Rethinking-OPD)，`87d4f704aa8e895f133118eef720606d388d52cc` | `src/Rethinking-OPD` |
| 环境与依赖快照 | Python 3.12.3、PyTorch 2.8.0+cu128、vLLM 0.11.0、Transformers 4.57.3、FlashAttention 2.8.3、Ray 2.50.0、Triton 3.4.0、NCCL 2.27.3 | `envs/rethinking-opd`、`requirements-rethinking-opd-local.txt` |

从 `src/Rethinking-OPD` 核验两个文件。AIME24 文件是当前启动器的验证集参数，10 步阶段关闭定期评测。

```text
039f3afd689c846985bd2bf58e55a2210a8b08a1a9e1f60dbc07107a5f341925  datasets/dapo-math-17k.parquet
dc3ae15e0236828eb95033a68aab60e19da7ea1afdaad80e26924e5f82d3d96f  datasets/test_data/AIME24/test.parquet
```

确认各模型索引引用的 safetensors 分片完整可读，师生词表映射一致，并验证 CUDA、四卡 NCCL 与依赖导入。用目标 venv 的 `bin/python` 直接启动，使脚本按次生成的 veRL 后端生效。旧机的 `opd-python` 包装器会注入另一份 veRL 源码。若新环境需 JIT 编译，确认 Python 头文件、CUDA 与编译器齐备。权重和原始回答留在数据盘。

## 新机通信和生成验收

1. 查看 `nvidia-smi`、`nvidia-smi topo -m`、`nvidia-smi nvlink --status`。确认训练用四卡实际通畅，并在空载测四卡 NCCL 64 和 256 MiB all-reduce。记录实际传输通道、延迟和带宽。用新机默认 NCCL 拓扑先测，旧机双卡的 `NCCL_P2P_LEVEL=PHB` 是针对其 PCIe 路径的设置。
2. 旧机四卡 256 MiB all-reduce 用时 1.35 秒，约 0.30 GB/s；GPU 0、1 两卡 63 毫秒，4.24 GB/s。涉及 2、3 的原始 PCIe 拷贝只有约 0.6–0.8 GB/s，四卡 NVLink 都不活跃。原四卡正式首步 494.9 秒，双卡热身后 126–139 秒。新机先完成通信测量，再判断训练步速。
3. vLLM 当前训练默认 eager。旧机在 16 题固定生成 8,192 token 的独立测试中，eager 15.79 秒，CUDA Graph 4.38 秒。图模式通过了两次同权重的休眠、重载、唤醒和生成校验，进程清理后仍 SIGSEGV。若要在新机采用图模式，先做带权重同步的真实单步并验证退出、第二次 rollout 和保存。选择的模式在两组保持一致。

## 新机执行顺序

1. 用仓库 `credit-grok` 的本目录，以及 `train.py` 和历史完整 A 启动参数。初始四卡配置可直接跑。完整 A 使用 Student Top-16、全词表归一化、student 概率权重、non-thinking、种子 42、64 题每题 1 条、1024 prompt token、2048 response token、温度 1、全参数 FSDP、学习率 1e-6 和全局梯度裁剪 1。调整打包、offload 或图模式时同时应用到两组，并记入实际配置。保持现有优化器和监督定义。
2. 运行单步真实 Grafting，检查 `completed.json`、`driver.jsonl` 和 `optimizer.jsonl`。确认梯度有限、参数实动、共享 embedding 仅计一次、完整分片覆盖和逐张量自适应范数匹配。比对真实 rollout、打分、更新时长及显存。
3. 从 Base 分别完成 AdamW 与 Grafting 第 1–10 步。保留两份第 10 步的模型、优化器、额外状态和 dataloader，及各步曲线。以两组训练表现判断是否继续到 50 步。若续跑，各组读取自己的第 10 步状态，使用相同设置和新输出目录。

从本目录执行下列命令。设定 `env_bin`、`reference`、`student`、`teacher`、`data`、`validation` 和新目录 `run` 的绝对路径，`reference` 指向上表的历史后端工作树。

```bash
set -e
"$env_bin/python" train.py "$reference" "$student" "$teacher" "$data" \
    "$validation" "$run/smoke" --arm graft --steps 1 --gpus 4
for arm in adam graft; do
    "$env_bin/python" train.py "$reference" "$student" "$teacher" "$data" \
        "$validation" "$run/$arm-10" --arm "$arm" --steps 10 --gpus 4
done
```

旧机原始文件位于 `/mnt/data/forkaudit/runs/qwen3-grafting-gen1`，其中 `replay.json` 和 `rollout/` 是完整回放，`smoke-retry/` 与 `smoke-fast-pair/` 是真实冒烟，`adam-10-fast-pair/{driver,optimizer}.jsonl` 是停止前的 7 步。`nccl-idle-*.log`、`cuda-*-probe.log` 和 `vllm-timing/` 保存硬件与生成诊断。

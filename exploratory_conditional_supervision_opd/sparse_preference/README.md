# 单查询候选偏好迁移

在历史四卡 OPD 运行环境使用 `.runtime/venvs/verl-agent-20bd331b/bin/python`。本目录的脚本通过独立的 backend 副本调用历史 veRL 训练器。历史驱动、数据、检查点和 CPU 冻结分数位于脚本内记录的原始存档路径。

1. 运行 `python -m unittest discover -s exploratory_conditional_supervision_opd/sparse_preference -p test_sparse.py -v`。
2. 进入本目录。已保存 A@25 时直接复用 `/tmp/sparse-opd-v1/capture-A25/batch.pt`。初次重建的入口为 `python capture_a25.py`，使用历史模型分片和 seed，核对五个哈希后才保存。
3. `python run.py` 依次执行 Base 和 A@25 的枚举、原生 FSDP 梯度与未查询对诊断、两组训练、第 50 步面板和长预算评测。独立子阶段入口为 `local.py`、`freeze.py`、`training.py`、`panel.py`、`evaluate.py`。历史 A/F 面板可用 `python panel.py --reference-only` 在 CPU 复核。
4. 每组的四分片原精度模型检查点分别保留在第 25 和第 50 步。当前主机使用独立临时挂载点保存检查点、合并后的评测权重及运行日志。迁移主机时可用 `SPARSE_OPD_ROOT`、`SPARSE_CHECKPOINT_ROOT`（单组训练入口）、`SPARSE_EXPORT_ROOT` 指定路径。恢复前请核对原始存档和已完成步骤。

直接查询方差、rollout 替代口径、种子与分析口径详见 DECISIONS.md。

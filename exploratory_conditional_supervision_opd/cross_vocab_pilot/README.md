# 跨词表 OPD pilot

在 ForkAudit 历史运行主机使用 .runtime/venvs/verl-agent-20bd331b/bin/python。文件位置与运行环境沿用 sparse_preference。模型、逐片段原始数据和作答文本写入 /mnt/data4/ForkAudit/cross-vocab-pilot，可用 CROSS_VOCAB_STORE 改写。默认单进程按层跨四卡，每卡设置分配上限。

1. 运行 assets.py 获取固定版本的 Phi 教师并验证 SHA-256，再运行 gold.py 冻结评测题目与错位位置。
2. 在本目录运行 python -m unittest -v test_pilot。运行 python evaluate.py Base。
3. 对 Direct-1、Functional-1 各运行一次 python train.py 组名，再运行 python evaluate.py 组名。
4. 运行 python report.py 核对两组的 512 次查询、留出题目、权重哈希、判分器和停止规则，生成 REPORT.md、results.json 与逐题结果。

历史答案提取和判分使用 /mnt/data/ForkAudit/math-opsd/conda-env/bin/python。模型权重与完整生成记录保存在数据盘。重新运行同名实验时使用独立结果目录。

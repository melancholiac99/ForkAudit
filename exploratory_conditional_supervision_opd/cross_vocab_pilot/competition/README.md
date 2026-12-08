# 自然高概率错位候选实验

沿用上级 cross_vocab_pilot 的两套词表、模型和原生对话模板。起始实现为 credit-grok 上 fc5e4c7944f1028aa00910f122159dc78da7ce56。使用仓库 .runtime/venvs/verl-agent-20bd331b/bin/python，在本目录按顺序运行以下程序。

1. panel.py 从历史 Base 候选缓存、Self 已存长回复和旧冻结训练批构造自然评测面板及独立更新批。历史缓存若已释放，可在 residual_recovery/high_probability_reversals 内用 forward.py support 和 forward.py Base 从指定权重及存档回复重建；不需要历史同词表教师得分。
2. phi.py 计算两候选原生 Phi 路径 log-odds 和两个复核训练批的教师分数。前缀树使用显式因果祖先 mask，附有独立前向比较和合成测试。
3. measure.py 0、measure.py 1、measure.py 2 分别从同一 Base 评价三种一次性参数更新。可用 --device cpu 或指定空闲 GPU。重算的 Base 分数和 rank 与历史缓存作比较，原批与上轮报告额外核对。计算使用全参数 FP32。执行中间文件保存在数据盘 cross-vocab-pilot/natural-competition。
4. results.py --final 按固定残差规则选取反转、计算连续误差和区间、导出逐项证据。report.py 写中文报告与来源清单。用 python -m unittest -v test_competition 运行 CPU 检查。

sites.jsonl.gz 每行是一道题一个自然位置的候选对和所有批次的更新前后 margin，列 a、b 是固定顺序的学生词表 ID，索引可回到 Self 归档。reversals.jsonl.gz 给出主面板的正、负残差端点和各自的局部上文。results.json 保存三批及固定子集的统计量。manifest.json 给出数据选择和源文件哈希；provenance.json 记录模型、程序和本次结果校验和。

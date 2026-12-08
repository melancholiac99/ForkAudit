# 片段评分诊断

该目录独立复核固定提交 02158a7ff150c3378123d03dc0a674cb8f8c8b3b。沿用父目录记录的模型、归档数据、分词器及运行环境。主分析与结果后补充的界线、病例选择、边界匹配和随机种子见 DECISIONS.md。所有模型前向均冻结参数。

在本目录使用仓库根目录下的 .runtime/venvs/verl-agent-20bd331b/bin/python。原始重建、候选对及固定模型得分写入数据盘 cross-vocab-pilot/score-audit。以下为生成顺序。

1. 运行 replay.py 与 precision.py，重建训练查询并核对原精度和 FP32 前向。check_archive.py 使用历史 /mnt/data/ForkAudit/math-opsd/conda-env/bin/python 重判保存的回复。
2. build.py 只读数据和分词器，生成固定主面板。score.py 在同批对两条路径评分，summarize.py 计算题级区间。boundary_inventory.py 定位每个不一致的内部边界。
3. extra.py 执行探索性词内和真实推理前缀检查，matched_neutral.py 在同样精度下重算对应的中性提示。默认使用 CPU 作为无空闲 GPU 时的回退。主面板使用 BF16。补充面板和 matched_neutral.json 的配对中性对照使用 FP32。
4. verify_labels.py 独立核验主面板全部标签。provenance.py 写入代码和证据的 SHA-256 及压缩的逐查询复核记录。使用 python -m unittest -v test_audit 运行 CPU 测试。report.py 从结果文件生成中文报告。pairs.jsonl.gz 每行给出一对的题号、来源、分词几何、两条绝对分数和配对差值。结果哈希与固定提交校验分别见各清单与 pilot_commit.json。

题级 bootstrap 描述已入选问题的变异。全对时经验重抽样区间退化，不能推断总体零错误。错位强度、数学错误类型和语料筛选在自然数据上可能相关。

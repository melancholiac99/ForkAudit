# 7168 训练的优化器诊断

训练从共同 Base 起跑。每一步记录两组自己的在线轨迹和实际参数变化。固定前缀从 DAPO 后段取 32 道去重题，冻结 Base 的 44,686 个续写位置、Base 的 top-16 支持和教师监督，在第 0、10、25、50 步重评分。第 5 步检查点未保存。以后从 Base 做完整 50 步时用启动器的 `--save-steps 5 10 25 50` 额外保留所需检查点，Base 权重作为第 0 步。

| 指标 | 记录频率 | 口径 |
| --- | --- | --- |
| GPU-hours | 每步及检查点 | 四卡乘以训练 step 计时；另用每段首个 launch log 到 checkpoint 保存时间估计占卡开销，包含进程初始化与保存，排除训练间隔和独立评测 |
| 训练 token | 每步 | 按 batch 累加非 padding 回答位置与含题目输入位置；每个位置只计一次，教师和学生重复前向不会重复计入 |
| 固定前缀 loss | 检查点 | 完整 A 裁剪目标，Base、AdamW、Grafting 共享参考分布和前缀 |
| 策略熵 | 每步在线、检查点固定 | 全词表自然对数熵，按有效回答位置加权。在线熵用各自采样状态，固定熵在共享状态测量 |
| 裁剪前梯度范数与裁剪比例 | 每步 | 记录 `clip_grad_norm_` 返回的原始全局 L2。大于阈值 1.0 的更新计为发生裁剪 |
| 实际参数更新范数与累计移动 | 每步 | 以 FP32 更新前后权重差的 L2 为准，绑权张量只计一次，累计量是每步 L2 的和 |
| Rollout 长度、触顶率和零长率 | 每步 | 按生成的回答记录。训练日志给出触顶与零长，非空且低于上限的比例另存为代理，无法从现有训练日志还原真实结束原因 |
| 测试推理长度、正常停止和截断 | AIME 各检查点 | 推理 token 平均值，vLLM `finish_reason=stop` 和 `length` 的计数，缺答为无闭合答案框 |
| KL to Base | 检查点 | 固定前缀全词表 `KL(student || Base)`，按回答位置加权 |
| 峰值显存 | 每步及检查点 | 记录训练 worker 的 PyTorch allocated / reserved 峰值统计，单位 GiB |

累计移动效率用固定前缀 loss 的累计改善除以实际走过的累计参数距离。置信区间以 32 道题为配对重采样单位，条件于这次训练的更新路径。路径不同，同时影响每步更新方向和长度。已有首步跨题同范数回放作为补充机制证据，本轮不增加反事实更新。

`score-checkpoints.sh` 导出 FP32 第 25、50 步权重并调用 `score_checkpoints.py`。该脚本使用训练服务器约定的本地模型与运行目录。需要已产生的第 10 步 FP32 导出、原固定前缀 panel、已验证的 FP32 veRL 导出后端。运行 `summarize.py <run-directory>` 生成逐步 CSV 与检查点 JSON。使用含 matplotlib 的 Python 运行 `plot_online.py <optimizer-diagnostics-directory>` 生成逐步曲线。

仅使用已有第 10 步固定 loss 时可单独运行 `summarize.py <run-directory> --available`，这份临时结果不含补算的固定熵和 KL。

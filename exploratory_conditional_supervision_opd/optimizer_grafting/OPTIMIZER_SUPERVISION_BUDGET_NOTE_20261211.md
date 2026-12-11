# 研究发现：优化器与 OPD 训练轨迹预算的交互（2026-12-11）

状态：实证发现已记录；优化器特有的监督预算规律为待检验假说。第一代 Grafting 保持原定义，不引入新的截断算法或修改优化器。

## 1. 反直觉观测

在 Qwen3-1.7B ← Qwen3-4B-Non-Thinking-RL-Math-Step500 的非思考模式数学 OPD 中，扩大训练回答上限并未提升第 10 步 Grafting 的长预算 AIME 准确率，反而降低了点估计。AdamW 两种长度的总命中数相同。

| 训练回答上限 | AdamW @10 | Grafting @10 | Grafting − AdamW |
|---:|---:|---:|---:|
| 2048 | 115/720 = 15.97% | 263/720 = 36.53% | +20.56 pp |
| 7168 | 115/720 = 15.97% | 225/720 = 31.25% | +15.28 pp |

两种训练长度都用 38,912 token 的长预算评测，AIME24/25 各 30 题，每题 12 次。共用 Base 为 86/720 = 11.94%。Grafting 的长减短准确率差为 −5.28 pp，按题配对 95% 区间 [−9.17, −1.67]，条件于已训练的两个检查点。长度与优化器的交互点估计（长组优势减短组优势）为 −5.28 pp；尚未计算交互本身的置信区间。AdamW 的命中总数相同不代表逐题结果或策略相同。

共同固定 Base 前缀上的改善近乎一致：

| 训练回答上限 | Base 固定 loss | AdamW @10 | Grafting @10 |
|---:|---:|---:|---:|
| 2048 | 0.264848 | 0.237911 | 0.230078 |
| 7168 | 0.264848 | 0.237587 | 0.230022 |

7168 下 Grafting 前 10 步实际生成 3,267,515 回答 token；2048 下最多 64 × 10 × 2048 = 1,310,720，即长组至少是短组的 2.49 倍。短组以更少回答 token 获得更高的长预算准确率，构成这两个观测点在“训练回答 token 成本—长预算 AIME 准确率”上的帕累托支配。但短组测试时平均推理长度更长（15,864 vs 11,957），因此不构成包括推理成本在内的全面支配，不能据此宣称所有预算下更优。

## 2. 推理行为：不能用长度单独解释

两组 Grafting 第 10 步各 720 条作答的逐条回放：

| 在 8192 测试 token 时及之后 | 2048 训练 | 7168 训练 |
|---|---:|---:|
| 已出现正确闭合答案框 | 155 | 178 |
| 已结束且从未出正确框 | 13 | 70 |
| 还在生成、未出正确框 | 552 | 472 |
| 后来首次出正确框 | 109/552 (19.75%) | 47/472 (9.96%) |

长训练组早段正确框更多，晚段新增正确框更少。出现了提前接受错答、长答仍走错、短答求解更高效等不同情况。两组剩余样本受各自策略筛选，条件成功率并非因果估计；无法从回放判断强制继续生成会挽回多少。正确框出现率也不等同于独立限长生成的最终正确率。

## 3. 同源环境的对照线索

R1-Distill-Qwen-1.5B ← JustRL-1.5B 的 Grafting @10：

| 训练回答上限 | AIME Macro |
|---:|---:|
| 2048 | 225/720 = 31.25% |
| 8192 | 228/720 = 31.67% |

点估计 +0.42 pp，未观察到 Qwen3 环境那样的下降。8192 组同场 AdamW @10 为 26.67%，Grafting 领先 +5.00 pp [1.94, 8.19]。此处短长训练来自不同硬件/packing 配置，短组 AdamW @10 未测；不能作严格的长度因果对照或断言两种长度等效。两对师生的初始对齐程度也尚未在同一指标下测定。

既有 OPD 关于轨迹截断和师生初始对齐度的研究提示：较高对齐的师生可能对更长监督更耐受，低对齐的师生可能更容易受到后段监督影响。我们这里的模式与这一方向相容，但不是独立验证其因果机制。

## 4. 新的研究假说与价值

**Optimizer-dependent supervision budget（优化器相关的监督预算）**：适合某个 OPD 优化器的轨迹长度／监督预算，未必适合另一个优化器。第一代 Grafting 可能以较少监督达到相近教师对齐程度；额外后段监督的边际收益可能较早耗尽，甚至改变学生的推理策略。

区别于已有“短轨迹也能学习”的工作，我们关注的是优化器 × 监督预算交互，及其是否随师生初始对齐程度变化。不是把轨迹截断当作新的算法贡献。

当前已观察到的是特定模型、特定第 10 步检查点上的长度敏感性差异；尚不能断言 Grafting 普遍对监督量更敏感、已达到能力平台、长监督本身有害，或因保留原始动量幅度导致此现象。轨迹长度同时改变监督量、位置组成、生成分布与动态 packing，不能视作只改变 token 数量的实验。单训练种子下的题级 bootstrap 不包含训练随机性。

## 5. 对后续实验的实际启发

- 不再默认长轨迹是更优的训练配方；短轨迹可作为下一轮规模验证的低成本起点，而非已证明的全局最佳长度。
- 优先复用已训练的检查点及当前评测，比较准确率随累计 GPU-hours、回答 token 的变化。若需验证交互，补齐 Qwen3 2048 的 AdamW/Grafting 长程曲线，再考虑最小长度消融；保持两种优化器的训练条件相同，报告训练种子与评测不确定性。
- 核心研究仍是 OPD 优化器的有效性、效率和泛化性，不要求突破最终能力上限，也不立即引入第三代方法。只有后续证据表明监督预算交互稳定存在，才值得专门深入机制。

## 6. 固定版本证据

- [Qwen3 2048 @10 评测](https://github.com/melancholiac99/ForkAudit/blob/91d928276a08d9dfd71185dbeadc023d4148179c/exploratory_conditional_supervision_opd/optimizer_grafting/nvlink_qwen3_20261211/eval-step10/REPORT.md)
- [Qwen3 7168 @10 共同固定前缀](https://github.com/melancholiac99/ForkAudit/blob/08a58c8c3a9b85b44f313d991103a490f3c65c67/exploratory_conditional_supervision_opd/optimizer_grafting/nvlink_qwen3_20261211_7168/REPORT.md)
- [两种训练长度 Grafting 的测试时长度及准确率区间](https://github.com/melancholiac99/ForkAudit/blob/81c68e9e7f9eeae53eb6feb881a6a05aee542d8e/exploratory_conditional_supervision_opd/optimizer_grafting/nvlink_qwen3_20261211_7168/test-time-length/REPORT.md)
- [1440 条作答逐条审计](https://github.com/melancholiac99/ForkAudit/blob/f3f3830f01735a53512bb6a522fc03e949b529da/exploratory_conditional_supervision_opd/optimizer_grafting/nvlink_qwen3_20261211_7168/test-time-length/per-answer/REPORT.md)
- [7168 50 步训练诊断和资源成本](https://github.com/melancholiac99/ForkAudit/blob/050e0de2240b619d0afe6cce70234c539c0d284b/exploratory_conditional_supervision_opd/optimizer_grafting/nvlink_qwen3_20261211_7168/optimizer-diagnostics/REPORT.md)
- [R1 2048 中间 AIME](https://github.com/melancholiac99/ForkAudit/blob/24b2856b3c2bacdc400681722491a947e5329774/exploratory_conditional_supervision_opd/optimizer_grafting/training/intermediate_aime/REPORT.md)
- [R1 8192 @10 对照](https://github.com/melancholiac99/ForkAudit/blob/7be494c470da343697776fb96cde93b735e359d5/exploratory_conditional_supervision_opd/optimizer_grafting/long_response/REPORT.md)

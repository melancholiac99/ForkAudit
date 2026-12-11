# 待保留 idea：阶段相关的张量学习价值与更新预算（2026-12-11）

状态：理论参照及有局部证据的研究假说，尚非新优化器。不改变当前第一代、Global Momentum pilot 或 4B 规模验证计划。等已有训练和有限步模块干预出结果再决定是否恢复。

## 1. 动机与已有证据

第一代在每个逻辑参数张量内恢复原始动量方向，保留 Adam 的张量更新半径。Global Momentum 则让各张量的半径正比于原始动量范数，并在冻结实验中匹配全模型的自适应更新 L2 范数。

同一 R1-Distill-1.5B ← JustRL-1.5B 的 2048 训练轨迹、同一权重和动量、固定 Base 前缀上的有限步对照：

| 检查点 | Grafting 改善 | Global Momentum 改善 | 配对差及题级 95% CI |
|---|---:|---:|---|
| Base 首步 | 0.0298049 | 0.0320008 | +0.002196 [0.0001455, 0.0043584] |
| 第25步 | 0.0020477 | 0.0026608 | +0.000613 [0.0002445, 0.0010089] |

但原始动量范数大，并不保证沿该方向多走有用。同一 layers.2.mlp.down_proj.weight 的更新能量占比在两次比较中均上升，留出一阶贡献却反转：

| 从 Grafting 到 Global Momentum | Base 首步 | 第25步 |
|---|---:|---:|
| 第2层 down_proj 能量份额 | 1.04% → 13.98% | 0.70% → 22.18% |
| 该矩阵一阶额外收益 | +0.012688 | −0.000638 |
| 全部 MLP（包含该矩阵） | −0.000529 | −0.001119 |
| 输出头 | +0.012698 | +0.002839 |
| 其余模块 | +0.009142 | −0.000251 |
| 全模型一阶预测 | +0.021311 | +0.001469 |

第25步只降低 MLP 总份额的一阶收益为 0.002445，只改变 MLP 内部半径配置为 0.001217，原始 Grafting 为 0.002165，完整 Global Momentum 为 0.003634。反向在 Global 配置上恢复高 MLP 份额为 0.002083。模块有限步干预在该归档时尚在运行。不能将这些参照依赖的交换视为可加的因果贡献。

## 2. 数学参照：按方向的实际学习价值而不是按动量幅度分配预算

令张量 b 的单位动量方向为

\[
u_b=\hat m_b/\|\hat m_b\|_2,\qquad \Delta\theta_b=-r_bu_b,\quad r_b\geq 0.
\]

零动量张量不参与该方向的预算分配。令固定独立目标的梯度为 \(g_b^{\rm heldout}\)，方向单位距离收益为

\[
s_b=\langle g_b^{\rm heldout},u_b\rangle.
\]

忽略共同权重衰减与高阶项，真实 loss 改善的一阶近似为

\[
\mathcal L(\theta)-\mathcal L(\theta+\Delta\theta)\approx\sum_b r_bs_b.
\]

在全模型更新半径约束 \(\sum_b r_b^2=R^2\) 下，若至少有一个正投影，由 Cauchy–Schwarz 不等式得到非负半径的一阶最优解：

\[
r_b^*=R\frac{[s_b]_+}{\sqrt{\sum_j [s_j]_+^2}},\qquad [x]_+=\max(0,x).
\]

最优一阶收益为 \(R\|[s]_+\|_2\)。如果允许总半径不超过 R，且所有 s_b 非正，则不走即可。若强制等式预算且无正投影，不能套用上述归一化公式。

三种策略的区别：
- Grafting：\(r_b\propto \|\hat m_b/(\sqrt{\hat v_b}+\epsilon)\|\)（归一化到总预算）。
- Global Momentum：\(r_b\propto \|\hat m_b\|\)。
- 理想的一阶价值分配：\(r_b\propto [s_b]_+\)。

这是一条依赖评价梯度的 oracle 参照，不是可直接部署的优化器，也不是对长期任务性能的证明。

## 3. 值得保留的研究假说

**张量内的动量方向与张量间的最佳预算配置应当分开研究；后者可能依赖训练阶段，以及原始动量方向对独立题目当前目标的迁移价值。**

动量较大的张量可能有正向学习价值，也可能保留已经滞后或不适合当前目标的方向。上面的反转支持这个问题值得研究，但并不能把反转唯一归因于动量滞后、曲率或某个固定模块的功能。仅两个检查点也不能建立普遍的阶段规律。特别是不能据此直接解释此前 1.5 代的任务收益。

## 4. 以后恢复研究时的最小路径（提案，不启动实验）

先等已启动的 MLP 有限步干预、无二阶矩固定系数 Momentum pilot 完成，避免重复诊断。若有必要进一步研究预算而非继续修改方向，复用已有 Base、25 步快照和冻结题集：

1. 用一部分独立于原动量构造的训练/校准题估计各张量沿动量的单位方向收益 s_b；将预算方案固定后在另一部分题上比较，再交换两半。不得在最终评价题上选择预算。使用同一全局范数、同一方向、同一权重衰减与有限步长。
2. 首先比较 Grafting、Global Momentum 与上述一阶参照的跨题版本。不要将同批 oracle 结果当作迁移证据。若极端集中导致有限步效果差，才考虑在原预算附近做保守混合/限制，而非盲目新增超参数。
3. 只有在留出有限步收益稳定迁移且额外计算成本可接受时，才研究用训练批次的分半投影等替代估计进行实际预算控制，并做真实训练/AIME 评测。并非当前必做实验，也不承诺能产生更好的优化器。

重要限制：首步完整 Global 相对 Grafting 的线性预测为 +0.021311，实际仅 +0.002196（线性预测约为实测差的 9.7 倍）；第25步分别为 +0.001469 和 +0.000613。有限步高阶项不可忽略。所有现有区间仅条件于归档权重、训练历史与题集，不涵盖训练种子差异。

## 5. 固定版本证据

- [首步预算对照](https://github.com/melancholiac99/ForkAudit/blob/3914e4645a10d83a8ea892dbc6c4ab1374d65d82/exploratory_conditional_supervision_opd/optimizer_grafting/momentum_budget/BASE_REPORT.md)
- [第25步预算对照](https://github.com/melancholiac99/ForkAudit/blob/03a4579d666afb5642e2751a8a73b10f609b377b/exploratory_conditional_supervision_opd/optimizer_grafting/momentum_budget/REPORT.md)
- [MLP 预算反转与一阶归因](https://github.com/melancholiac99/ForkAudit/blob/9558f7e50e9d8e8b9f96bf28394129c374455ac8/exploratory_conditional_supervision_opd/optimizer_grafting/momentum_budget/MLP_REPORT.md)
- [已启动模块干预协议](https://github.com/melancholiac99/ForkAudit/blob/9558f7e50e9d8e8b9f96bf28394129c374455ac8/exploratory_conditional_supervision_opd/optimizer_grafting/momentum_budget/PROTOCOL.md)

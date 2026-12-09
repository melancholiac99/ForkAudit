# 跨词表 OPD 的停止监督复核

Qwen3-8B（关闭思考模式）指导 Phi-3.5-mini-instruct。冻结教师给学生自己采样的数学作答逐位置评分，分别使用两个模型的原生聊天模板。三个实验组从相同学生初态开始，各自重新采样训练轨迹，仅共享第一批。训练为 50 个全参数 AdamW 更新，每步 64 个 DAPO 提示、每题一条采样、温度 1、2048 个输出 token 上限、学习率 1e−6。标准解答和判题分数未进入损失。按整个 batch 的受监督位置数归一化。训练题要求末行 Answer:，评测提示要求使用 LaTeX 方框。

BPM 将教师分布按字节关系投到学生词表并进行跨 token 修正，内容损失使用广义 JSD（β=0.5）。Mass 仅在严格对齐的内容位置重分配流入共享候选的总概率，之后走同一修正。Strict 仅在严格对齐的内容位置，对学生选出的共享 Top-16 条件分布计算反向 KL。Strict 的支持集和行筛选都排除了停止符。

## 停止与截断的实现

Phi 的生成停止 ID 为 32007、32001、32000。训练和贪心评测使用相同集合。已检查三组共 9600 条训练轨迹和四组共 1872 条短预算评测输出。所有 stop 输出都以集合中的 ID 结束，所有 length 输出都没有生成这些 ID，中途也没有出现被忽略的停止符。

对自然停止的轨迹，上游内核读教师在最后内容之后的隐藏状态，将 151645 和 151643 的概率相加，作为学生实际生成的停止 ID 的软目标。其余词构成另一个事件，停止行使用前向 KL。按此二元损失，停止 logit 的直接梯度为学生在该 ID 的概率减去教师停止概率。内容边界行也可以接收教师的停止概率。本地测试在学生概率 0.5、教师概率约 0.1 时，BPM 和 Mass 的停止行梯度都约为 +0.4，Strict 为零。

本地适配器直接使用 rollout 返回的 token。在达到长度上限的样本上没有最后的显式停止行。锁定版本的上游预处理会在末尾不等于 tokenizer.eos 时追加一个学生 EOS，内核在多个停止符中只读第一个。对真正停止且已有聊天结束符的样本，额外 EOS 不会成为第二个训练目标；对被截断的样本，这会增加一个由教师软概率监督的位置。将截断处设为必停会改变目标。该预处理差异已从两端代码核实，其对最终退化的因果贡献尚未测量。

## 训练期间与独立评测的表现

| 组别 | 每连续 640 条训练回答中的截断数，按时间顺序 | 截断训练轨迹贡献的生成 token 比例 | 8192 仍触顶 | 其中尾部高度重复 |
|---|---|---:|---:|---:|
| Base | — | — | 9 | 7 |
| BPM | 9 / 25 / 35 / 69 / 98 | 15.5% | 61 | 54 |
| Mass | 14 / 22 / 51 / 66 / 109 | 16.7% | 67 | 50 |
| Strict | 11 / 26 / 49 / 97 / 165 | 21.7% | 84 | 60 |

尾部高度重复指最后 512 个 token 中，505 个重叠的 8-gram 有不足一半互异。该指标描述生成行为，不能定位首次进入重复的原因。连续训练块题目不同。独立的固定 468 题上，2048 上限下 Base、BPM、Mass、Strict 的截断数依次为 10、79、71、111。

## 首批自然停止位置的只读探针

按存档顺序选首批前 8 条自然停止作答。教师在真实终点的停止概率中位数为 90.22%，范围为 27.68%–99.97%。在 7/8 个位置，停止词是教师概率最高的下一个 token。在 4/8 个位置，教师停止总概率低于 Base 学生给实际结束 ID 的概率。教师即便首选停止，也可能给它低于学生的概率。以下为 CPU 近似前向，与原 BF16 GPU 运行可能有小幅数值差异。

| 原批次行 | 实际结束 ID | 教师停止总概率 | Base 学生在实际 ID 的概率 |
|---:|---:|---:|---:|
| 1 | 32007 | 99.126% | 99.902% |
| 2 | 32007 | 97.356% | 95.623% |
| 3 | 32007 | 93.799% | 31.114% |
| 4 | 32007 | 79.074% | 91.175% |
| 5 | 32007 | 86.645% | 99.298% |
| 6 | 32007 | 27.681% | 99.442% |
| 7 | 32007 | 52.525% | 26.809% |
| 8 | 32007 | 99.972% | 37.652% |

选择条件排除了未能停止的轨迹；探针无法解释后期循环从哪一步开始，也无法分离共享参数更新和停止行本身的贡献。任务准确率的记录成立，输出终止退化限制了对蒸馏整体质量的解释。

## 复现与索引

在原训练 Python 环境按顺序运行 python audit.py counts、python audit.py teacher、python audit.py student 和 python -m unittest -v test_stop。无需 GPU。

[本地训练器](https://github.com/melancholiac99/ForkAudit/blob/0e3ca1aeb1d5ddca1e1bbcbf23ece58c8cf52989/exploratory_conditional_supervision_opd/bpm_mass/train.py) · [本地损失适配](https://github.com/melancholiac99/ForkAudit/blob/0e3ca1aeb1d5ddca1e1bbcbf23ece58c8cf52989/exploratory_conditional_supervision_opd/bpm_mass/objective.py) · [上游预处理](https://github.com/K1XE/BPM/blob/e3d78a9c222f741dae28d97a43869f8aeaad7a31/slime_plugins/bpm/teacher/bpm_teacher_tokens.py#L93) · [上游停止行](https://github.com/K1XE/BPM/blob/e3d78a9c222f741dae28d97a43869f8aeaad7a31/slime_plugins/bpm/loss/bpm_megatron.py#L1478) · [8192 追加评测](https://github.com/melancholiac99/ForkAudit/blob/2ed32a1b1270570d2b8d58530aedc62a8a4c8dd8/exploratory_conditional_supervision_opd/bpm_mass/long_budget/REPORT.md)

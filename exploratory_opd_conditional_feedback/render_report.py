"""Render the report from verified conditional-feedback artifacts."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
def read(name):
    return json.loads((root/name).read_text())

def table(header, rows):
    return '| '+' | '.join(header)+' |\n| '+' | '.join('---' for _ in header)+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)

def interval(pair):
    return f"{pair['pp']:+.2f} [{pair['ci'][0]:+.2f}, {pair['ci'][1]:+.2f}]"

f=read('final.json')
e=read('evaluation_cost.json')
cost=read('training_cost.json')
probe=read('frozen_results.json')
tasks=['aime24','aime25','math500']
arms=['B0','A','B','C']
macro=f['two_aime_macro']
parts=['# 当前状态的教师反馈能否用跨题校准替代？',
'''在这次 50 步短前缀 OPD 实验中，使用当前状态真实教师反馈的 A 组取得了最大的收益。两项 AIME 等权平均，原版 OPD 相对初始学生提高 4.86 个百分点；跨题随机监督 B 提高 0.97 点，跨题条件均值 C 提高 0.69 点。与 A 配对比较，两组的差值区间都在零以下。B 和 C 之间的差异仍未分辨。''',
'## 任务准确率',
table(['指标','初始学生 B0','A 原版','B 条件随机','C 条件平均'],[[t]+[f"{100*f[t]['models'][a]['accuracy']:.2f}%" for a in arms] for t in tasks]+[['两项 AIME 等权']+[f"{50*sum(f[t]['models'][a]['accuracy'] for t in tasks[:2]):.2f}%" for a in arms]]),
'''AIME 的每套 30 题各采样 12 次，上限 38,912 token；MATH-500 每题两次，上限 32,768。四个模型使用相同的聊天模板、题目种子、解码器和判分器。研究者在看到基线 AIME24 结果后取消了 HMMT25，以下两竞赛主读数按修订口径报告。''',
'## 题级配对差',
table(['比较（百分点）','AIME24','AIME25','两项 AIME 等权','MATH-500'],[[k]+[interval(x[k]) for x in [f['aime24']['paired'],f['aime25']['paired'],macro,f['math500']['paired']]] for k in macro]),
'''每题先平均各次采样，使用种子 20261124，题级有放回配对重抽 10,000 次；同一基准的所有比较共享索引，宏平均在每次抽样中分别对两项竞赛等权合并。表中为逐项 95% 百分位区间。MATH-500 的 A−B0 区间下界为 1.20 点，上次基线报告为 1.30 点；两份脚本遍历基准的顺序不同，同一随机种子产生了不同的题级重抽索引。准确率和点估计一致。''',
'''按登记，A−B0 的竞赛宏平均区间下界大于零，可计算收益保留比例。B 的点估计保留 20.0%，C 保留 14.3%，均低于探索性参考值 70%。两者相对初始学生的配对区间均跨零。这些比值是单种子点估计；区间只反映题目抽样波动。''',
'## 监督构造、强度与匹配质量',
'''训练使用同一初始 R1-Distill-Qwen-1.5B、冻结的 JustRL 教师、DAPO 题序、种子 42、四卡全参数 FSDP、学习率 1e-6、每步 64 题、每题一条最多 2,048 token 的学生轨迹。三个组保留学生 Top-16 候选、接收位置的归一化学生权重及原策略比率损失。A 使用当前状态的向量。B 从全局批次的另一半题目、同一概率特征桶中有放回抽取整条反馈，按候选排名对应。C 使用相同供体池的向量均值。各组从同一初始模型独立生成自己的训练轨迹。''',
'''独立的 32 题用于冻结三个学生特征的四分位边界，另 32 题、2,048 个位置用于共同的冻结诊断。M 是每个位置按接收状态学生概率加权的反馈平方和，再对位置取均值。RMS 等于 M 的平方根。''',
table(['共同冻结前缀','M','RMS','正反馈分量','平均绝对反馈','概率加权均值'],[[a,f"{probe[a]['M']:.3f}",f"{probe[a]['M']**0.5:.3f}",f"{100*probe[a]['positive']:.2f}%",f"{probe[a]['abs_mean']:.3f}",f"{probe[a]['weighted_mean']:.3f}"] for a in 'ABC']),
'''匹配后供体距离中位数为 0.0090，未匹配的跨半批随机来源为 0.1485。冻结诊断中的 2,048 个接收位置使用了 1,288 个不同供体，1.12% 的位置需要回退到较粗分桶。按候选排名分别计算反馈方差，再对 16 个排名等权平均，A、B、C 分别为 14.093、14.054 和 0.784。冻结结果文件还包含逐排名、逐桶反馈均值、方差、符号比例、分位数与供体重复使用分布。''',
table(['实际训练（按有效位置加权）','应用反馈 M','同一轨迹原反馈 M','RMS 比','回退位置','平均特征距离','Top-16 质量'],[[a,f"{cost[a]['M']:.4f}",f"{cost[a]['same_state_M']:.4f}",f"{cost[a]['rms_ratio']:.3f}",f"{100*cost[a]['fallback']:.3f}%",f"{cost[a]['feature_distance']:.3f}",f"{100*cost[a]['top16_mass']:.2f}%"] for a in 'BC']),
'''B 的实际 RMS 比同一轨迹上的原反馈高约 11%，因此弱监督幅度不足以解释 B 的全部落差。C 的实际 RMS 只剩约 39%，条件内正负抵消是解释 C 结果时的重要混杂因素。按登记未对 C 做强度补偿。B 同时改变了排名与 token 的对应、跨位置相关性，并允许供体复用。由此可以判定这套粗概率匹配不足以保留大部分收益，仍不能判定教师教会了哪一条数学知识，或排除更丰富的通用校准。''',
'## 训练和评测成本',
table(['50 步正式训练','生成 / 有效监督 token','四卡墙钟（分）','分配 GPU 小时','教师打分（秒）','每步均耗（秒）','自然结束率'],[[a,f"{cost[a]['generated_tokens']:,}",f"{cost[a]['wall_seconds']/60:.2f}",f"{cost[a]['allocated_gpu_hours']:.3f}",f"{cost[a]['teacher_scoring_seconds']:.1f}",f"{cost[a]['step_seconds']/50:.2f}",f"{100*cost[a]['natural_fraction']:.2f}%"] for a in 'ABC']),
'''A 的墙钟取自正式运行回执；B、C 使用启动日志创建至验证回执完成的墙钟，精确度约一秒。GPU 小时按四卡分配时长计算，教师打分属于总耗时中的一个阶段。正式训练成本单列，不含冻结诊断、单步核验、权重合并及评测。B/C 每步仍在所有有效位置查询教师，本轮未实现教师查询节省。''',
table(['评测','状态','平均 token','自然结束','触顶','缺答','重复 8-gram','新增评测卡时（小时）'],[[t,a,f"{v['mean_tokens']:,.0f}",f"{100*v['natural']:.2f}%",f"{100*v['cap']:.2f}%",f"{100*v['missing']:.2f}%",f"{100*e[t+'/'+a]['repeat_8gram_fraction']:.2f}%",f"{e[t+'/'+a]['eval_lane_hours']:.2f}" if a in 'BC' else '复用'] for t in tasks for a,v in f[t]['models'].items()]),
'''重复指标按回答计算滑动 8-gram 中重复出现的窗口占比，再按回答等权平均。这个指标仅标记文本重复。B、C 的三项评测分别合计约 2.14 和 2.16 卡时。新增评测卡时为各 TP=1 分片从首条引擎日志到结果回执的时间之和，包含加载、生成与判分。''',
'## 固定预算准确率',
table(['基准','模型','4k','8k','16k','24k','32k','完整'],[[t,a]+[f"{100*v['budgets'][str(b)]:.2f}" for b in [4096,8192,16384,24576,32768,max(map(int,v['budgets']))]] for t in tasks for a,v in f[t]['models'].items()]),
'''预算表数值为百分比，对同一次长生成按 token 回切并重新判分。A 在三个基准的平均输出均短于 B、C，完整预算下准确率均更高。''',
'## 结论与范围',
'''本轮最有辨识力的是 A 与 B 的比较。B 保留了相当强的教师反馈，但打乱了它与具体推理状态的对应，竞赛宏平均和 MATH-500 都落后于 A。这支持状态对应关系在本设置中有实际价值。仅凭三项学生概率特征得到的条件均值未达到后续推进参考值，现有证据不足以推进脱离逐状态教师查询的训练。B 与 C 的配对区间较宽，尚难区分保留桶内波动的价值。仅测一个训练种子、一个训练终点和当前分桶规则。''',
'## 复现与归档',
'''[模型版本、环境与检查点哈希](environment.json) · [方案](PROTOCOL.md) · [分桶、种子与队列修订](DECISIONS.md) · [训练入口](train.py) · [反馈实现](feedback.py) · [单测](test_feedback.py) · [冻结诊断](frozen_results.json) · [训练逐步日志、供体池和有效配置](training/) · [逐题正确条数](per_question_correct.json) · [完整配对区间与预算读数](final.json) · [成本](training_cost.json) · [轨迹路径与 SHA-256](shards.json) · [原版 A 对照](../exploratory_short_prefix_opd/REPORT.md)''',
'''原始逐条回答与模型权重保存在服务器。48 个分片共 6,880 条回答，经 SHA-256、评测权重、grader、种子、题目与采样索引核验。可在归档服务器运行 `audit_results.py` 复算指标，再运行 `render_report.py` 生成本报告。'''
]
(root/'REPORT.md').write_text('\n\n'.join(parts)+'\n')

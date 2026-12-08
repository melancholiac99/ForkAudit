# 共同文本片段上的跨词表 OPD

在 ForkAudit 历史主机使用 .runtime/venvs/verl-agent-20bd331b/bin/python。模型、逐片段训练记录、完整作答与哈希对应的评测输入写入 /mnt/data4/ForkAudit/cross-vocab-pilot，可用 CROSS_VOCAB_STORE 改写。

1. 用 assets.py 下载、逐文件校验 Phi-3.5-mini-instruct。运行 gold.py 固定题目、片段和长度匹配。运行 python -m unittest -v test_pilot 核对片段、移位评分及 AdamW。
2. 当前主机用 python run.py。调度器确认原实验已经按指令暂停或已释放对应评测卡，并连续两次检测空闲后运行。每个进程只用一张卡，两组可分别在两卡上进行。Base 和 Phi 可以在其他已释放的卡上单独评测，结果采用同一个逐模型锁。其他主机可自行设置 CUDA_VISIBLE_DEVICES 为一个空闲设备，依次运行 python train.py Direct-1 和 python train.py Functional-1。
3. 对 Base、Direct-1、Functional-1、Phi 运行 python evaluate.py 模型名。分词及监督公式见 DECISIONS.md；教师用自己的模板与结束符。判分复用历史 conda 环境和同一答案提取函数。
4. python report.py 验证训练预算与检查点，生成题级配对报告、每题结果和文件哈希。每次独立复现实验应同时使用独立的代码副本和结果目录。

学生使用 BF16，AdamW 保留完整 FP32 主权重及两个矩。教师冻结并按层放到 GPU，只有指定共同片段的条件 log 概率总和送入学生的反馈接口。

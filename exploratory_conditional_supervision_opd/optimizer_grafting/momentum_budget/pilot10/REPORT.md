# Global Momentum 第 10 步评测

R1-1.5B 短轨迹 OPD，batch 64，回答上限 2048 tokens。Global Momentum 使用 Base 首步校准的固定动量系数 0.03580536。两组均取第 10 步检查点。

| 方法 | AIME24 | AIME25 | 宏平均 | 固定前缀 loss ↓ |
|---|---:|---:|---:|---:|
| Global Momentum | 125/360 | 96/360 | 30.69% | 0.238238 |
| 第一代 Grafting | 130/360 | 95/360 | 31.25% | 0.239845 |

同一批 32 道题使用 Base 固定前缀，逐题 loss 等于 Base 同题 loss 减去冻结目标改善量。Momentum 平均多降 0.001607。AIME 每年 30 题，每题 12 次采样，Momentum 两年净少 4 次命中。单训练种子，仅比较本次两个检查点。历史 AdamW 缺少第 10 步同口径评测。

[逐题 AIME](aime.csv) · [逐题固定前缀 loss](fixed_prefix.csv) · [八个分片回执](receipts.json) · [训练配置](config.json) · [逐步在线 loss 曲线](../loss10.png)

运行 `python archive.py /path/to/momentum-pilot10` 可从已归档的本地生成分片重建两张逐题表。脚本核验分片 SHA-256、权重与评分器的一致性、逐题提示 token 哈希及样本唯一性。

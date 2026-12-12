# Qwen3 早期 AIME 收益与训练 token

Grafting 和 Momentum 都在第 10 步超过了本实验已评测的 AdamW 检查点。用 7168 AdamW 第 25 步作参考，两组分别消耗它 **25.18%** 和 **25.63%** 的累计训练回答 token。

| 方法 | 训练回答上限 | 训练步 | 累计训练回答 token | 含 prompt 的 token | AIME24/25 | 平均评测回答 token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AdamW | 2048 | 25 | 2,607,084 | 2,841,722 | 30.00% | 12,399 |
| AdamW | 7168 | 25 | 4,834,114 | 5,068,752 | 31.53% | 13,851 |
| AdamW | 7168 | 50 | 14,077,442 | 14,549,652 | 31.11% | 12,084 |
| Grafting | 2048 | 10 | 1,216,992 | 1,310,027 | 36.53% | 15,864 |
| Momentum | 2048 | 10 | 1,238,847 | 1,331,882 | 38.33% | 16,932 |

| 第 10 步对照 | 相对 2048 AdamW @25 | 相对 7168 AdamW @25 |
| --- | ---: | ---: |
| Grafting | +6.53 [ +2.92, +10.56 ] | +5.00 [ +1.53, +8.61 ] |
| Momentum | +8.33 [ +4.03, +13.06 ] | +6.81 [ +3.33, +10.56 ] |

差值以百分点计。各 AIME 面板使用相同 60 道题、每题 12 次、Non-thinking、38,912 token 上限。95% 区间按年份分层、按题配对，条件于本次训练种子。训练 token 由原始日志的每步平均 prompt 和回答长度乘全局批大小 64 后累加。实际评测生成长度另列。

《Vanishing Learning Signals》公开的 AdamW 曲线每隔 10 步记录一次，Top-16、每 prompt 一条 rollout、训练回答上限 7168。两届 AIME 相同权重下，第 50 步为 33.33%，已记录最高点在第 170 步，为 35.21%，第 200 步为 31.04%。Momentum @10 的 38.33% 比论文峰值高 3.13 个百分点。论文评测每题 8 次，生成上限 31,744 token。论文第 200 步的三项宏平均 43.94% 另含 AMC23。 [论文原始曲线](https://github.com/leizhao7/opd-learning-signals/blob/main/docs/website-assets/training-curves.csv) · [论文评测协议](https://arxiv.org/html/2610.11247v1#A5)

[Momentum 第 10 步](eval-step10/EVALUATION.md) · [2048 AdamW 和 Grafting 第 25 步](../nvlink_qwen3_20261211_2048_step25/REPORT.md) · [共享固定前缀](FIXED_PREFIX.md)

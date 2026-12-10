# AIME25 response audit

This post-hoc analysis verifies four archived shards per method, 30 questions and 12 sampled responses per question. All 1,800 correctness flags reproduce the published per-question counts. Run `audit.py` with the local benchmark parquet and archived shards to regenerate `results.json`. That file records SHA-256 hashes for all 20 inputs. Question numbers in the discussion start at 1. Machine-readable indices start at 0.

| AIME25 measure | Base | AdamW | Grafting | Fixed fusion | Fusion + budget |
| --- | ---: | ---: | ---: | ---: | ---: |
| Correct responses | 88 | 102 | 110 | 102 | 109 |
| Questions with at least one success | 14 | 16 | 15 | 16 | 16 |
| Correct responses on the eight declines | 41 | 50 | 58 | 46 | 56 |
| Missing extracted answer among errors on the eight | 0 | 1 | 0 | 4 | 3 |
| Length stop among errors on the eight | 1 | 1 | 0 | 3 | 3 |

Fixed fusion lost observed coverage on questions 21 and 24 and gained it on 14, 20 and 23 relative to Grafting. The eight questions selected for lower fixed-fusion scores are 2, 3, 8, 16, 19, 21, 22 and 24. On these questions, the increase of 12 incorrect responses splits into four additional missing answers and eight additional responses with an extracted wrong answer. The subsequent gain of ten splits into one fewer missing answer and nine fewer extracted wrong answers. These are differences in counts across runs. They do not identify trajectories individually restored by the optimizer. Selection on the observed decline also favors rebound on remeasurement.

On the three questions with 4–9 Base successes (2, 8, 19), hits out of 36 were 20, 26, 21 and 26 for AdamW, Grafting, fixed fusion and fusion + budget respectively. This subgroup has three unique problems.

Across all 30 questions, no final error in any arm was graded correct at an earlier archived token budget (4,096 through 32,768). In the eight-question subset, no final error contained the gold integer inside a simple numeric LaTeX box. Intermediate unboxed conclusions and corrections between checkpoints can escape these probes.

A directly inspected example is question 19, sample index 0. All three trained variants considered here decomposed the logarithmic product into telescoping products. Grafting and fusion + budget computed the two factors as 31/13 and 3 and answered 106. Fixed fusion inverted factors in its final simplification and answered 406. Fixed fusion also solved this problem using the same decomposition on sample index 1. This illustrates within-strategy variation. The example does not estimate the frequency of early strategy changes across the panel.

Each method has one training trajectory. Twelve generations per question measure empirical sampling performance. The eight selected declines, overlapping test questions and different training environments limit optimizer-level causal attribution.

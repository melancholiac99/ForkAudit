# Two-GPU complete-A training and long evaluations

Both methods ran 50 updates from Base. Fixed fusion uses a tensorwise 0.75 momentum / 0.25 Adam direction mix. The budget arm adds the preregistered transfer of step length between matched tensors. Each task uses four logical shards per arm. AIME samples each of 30 questions 12 times per year; MATH500 samples each question twice. AIME macro weights the two years equally.

| Evaluation | Fixed fusion | Fusion with budget transfer | Difference in pp [95% paired interval] |
|---|---:|---:|---:|
| AIME24 | 44.72% | 46.67% | +1.94 [−1.94, +5.56] |
| AIME25 | 28.33% | 30.28% | +1.94 [−1.39, +5.56] |
| AIME macro | 36.53% | 38.47% | +1.94 [−0.56, +4.44] |
| MATH500 | 87.90% | 86.20% | −1.70 [−3.50, +0.10] |

Budget transfer had a higher AIME point estimate and a lower MATH500 point estimate. All paired intervals include zero. The intervals resample questions conditional on one training seed.

Verified all 24 compressed-shard hashes and row counts, both exported weight hashes, and a common grader hash. Rerunning the report function reproduced results.json and per_question.json byte for byte. The launcher arguments and shard receipts are archived beside this report.

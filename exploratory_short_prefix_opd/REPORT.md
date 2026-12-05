# 2,048-token short-prefix OPD baseline

The 50-step student improved on all three retained benchmarks while generating fewer tokens on average. The equal-weight AIME24/AIME25 gain was 4.86 percentage points (paired 95% interval 2.22 to 7.64). This single-seed result supports using this setup as the ordinary OPD control for the conditional-feedback experiment. The researcher removed HMMT25 after seeing AIME24. The revised two-contest macro is exploratory.

## Training cost

Four A800-SXM4 40 GB GPUs, 64 prompts per update and one on-policy response per prompt. Both profiles ran three real updates from the initial student. Warm measurements average steps 2–3 for the profiles and 2–50 for the formal run. Times are seconds. Total wall time includes startup.

| Run | First step | Warm step | Rollout wall | Generation | Weight sync | Student logprob | Teacher scoring | Actor update | Total wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| profile-1024 | 23.68 | 19.34 | 10.41 | 5.87 | 0.71 | 0.82 | 1.52 | 6.14 | 130.89 |
| profile-2048 | 35.55 | 30.55 | 16.65 | 12.00 | 0.71 | 1.42 | 2.75 | 8.92 | 164.91 |
| baseline-2048 | 35.88 | 30.33 | 16.66 | 12.03 | 0.70 | 1.43 | 2.73 | 8.70 | 1614.26 |

Generation and weight synchronization are subphases of rollout wall time. Increasing the training cap from 1,024 to 2,048 increased warm step time by 58%. The fresh 50-update run took 26 min 54 s (1.79 allocated GPU-hours). Only the 2,048-token run was evaluated for accuracy.

## Long thinking evaluation

Each cell below uses the same questions, template and grader for both states. AIME uses 30 questions × 12 samples and a 38,912-token cap. MATH-500 uses 500 questions × 2 samples and a 32,768-token cap. Percentile intervals resample whole questions, paired across checkpoints, 10,000 draws with seed 20261124.

| Benchmark | Initial student | A@50 | Difference in points [95% CI] | Mean tokens, initial → A | Length stops, initial → A | Missing answers, initial → A |
|---|---:|---:|---:|---:|---:|---:|
| aime24 | 29.17% | 35.00% | +5.83 [1.67, 10.56] | 17,108 → 14,344 | 7.22% → 3.89% | 6.67% → 3.06% |
| aime25 | 24.44% | 28.33% | +3.89 [1.11, 7.22] | 16,177 → 14,076 | 6.39% → 3.06% | 5.56% → 2.78% |
| math500 | 84.20% | 87.50% | +3.30 [1.30, 5.40] | 5,461 → 4,732 | 1.40% → 1.20% | 1.20% → 1.20% |

## Accuracy by available token budget

Values are percentages from offline truncation and regrading of the same generated responses. The final column uses each dataset’s full cap. At 8,192 tokens A@50 already exceeds the initial student on all three datasets.

| Dataset | State | 4,096 | 8,192 | 16,384 | 24,576 | 32,768 | Full |
|---|---|---:|---:|---:|---:|---:|---:|
| aime24 | B0 | 10.00 | 21.94 | 27.22 | 29.17 | 29.17 | 29.17 |
| aime24 | short50 | 12.78 | 26.11 | 33.61 | 35.00 | 35.00 | 35.00 |
| aime25 | B0 | 13.06 | 18.61 | 23.61 | 24.17 | 24.44 | 24.44 |
| aime25 | short50 | 15.56 | 23.61 | 28.06 | 28.33 | 28.33 | 28.33 |
| math500 | B0 | 65.60 | 77.60 | 83.50 | 84.00 | 84.20 | 84.20 |
| math500 | short50 | 70.20 | 82.40 | 87.00 | 87.50 | 87.50 | 87.50 |

## Verification and artifacts

Recomputed the reported per-question differences, paired intervals, budget accuracies and length metrics from all 24 hashed shards (3,440 answers). Verified question/sample coverage, grader and model hashes, both four-shard model checkpoints, the merged @50 weights and logged step timings. Model weights and full trajectories reside at the server paths in the manifests. The intervals quantify question sampling for this one run. These measurements do not establish persistence beyond 50 updates.

[Full results](final.json) · [Per-question counts](correct_counts_by_question.json) · [Trajectory receipts](trajectory_manifest.json) · [Model hashes](checkpoint_manifest.json) · [Training logs and timings](training/) · [Verification script](archive.py)

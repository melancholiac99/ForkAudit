# AIME24 scoring and attribution audit
Re-decoded 1,800 archived token sequences across five runs, regenerated prompts from the benchmark, re-extracted final boxed answers and graded against the dataset gold. Every label matched. Strict decimal integer equality yielded the same hit totals. Each run had 30 questions × 12 samples, unique response token sequences within question, the historical seed and response cap, and matching shard/grader receipts. Verified both new exported weight hashes against all respective evaluation receipts. The train parquet and AIME24 file match the historical overlap-audit digests. This check does not establish absence of semantic or pretraining overlap.

|Arm|Correct out of 360|Accuracy|
|---|---:|---:|
|Base|105|29.17%|
|Complete A AdamW|126|35.00%|
|First-generation Graft|148|41.11%|
|Fixed fusion|161|44.72%|
|Fixed fusion with budget transfer|168|46.67%|

Within the matched two-rank experiment, budget minus fixed gives seven net hits, +1.94 pp, paired question bootstrap 95% interval [-1.67, +5.56] pp. Twelve questions improved, six declined and twelve tied. First-step valid tokens were 130169 for both arms; gradient norms 2.370621 and 2.370613. Both runs completed 50 distinct updates. Their effective arguments agree after normalizing output paths. The 4-rank historical Graft first step had 129979 valid tokens and gradient norm 2.334154. Changes in FSDP rank count, rollout streams and dynamic microbatch sizes constrain attribution to comparisons against historical controls. The archived 35.83% historical Graft and 31.67% historical AdamW figures are two-year macro scores.

Run rescore.py with the historical math evaluation environment on the archive host. Frozen primitive correctness and matched-KL findings belong to a separate experiment.

## Effective training reduction
All three Grafting-family runs recorded exactly 50 steps at a constant LR of 1e-6, batch and PPO minibatch 64, one response per prompt. They use the same Base, teacher and train parquet paths. The actor accumulation loop and PPO loss implementation are byte-identical across the three archived backends. Dynamic packing uses a 32768-token limit in the four-rank job and 8192 in both two-rank jobs. The native token mean is evaluated within each microbatch, then scaled by its number of sequences divided by the local PPO minibatch size. After rank averaging, a microbatch with n sequences and T valid tokens contributes approximately n/(64T) per valid token in the ordinary unmasked-format case. Thus different packing can change effective weights when response lengths vary. The observed response token totals range from 97.50% to 100% of the 64×2048 cap for historical Graft, 96.85% to 100% for budget, and 97.03% to 100% for fixed. These counts do not quantify the shift in gradient direction or its task effect. Attribution to budget transfer uses the matched two-rank comparison.

# Which wrong C candidate instructions turn around?

On the original 665 grid comparisons the trajectory-only step was positive for 373 (56.09%). Of 439 negative self-only actual AdamW responses, 211 turned positive (48.06%). Conversely, 64 initially positive responses became negative. The 439 comparisons span 63 prompts. All source interventions start at the same Base and empty optimizer state.

| Feature block | Held-question AUC for a true reversal | Conditional prompt bootstrap 95% interval |
|---|---:|---:|
| Token class | .475 | .419–.536 |
| Other-position lexical recurrence | .435 | .379–.504 |
| Conditional entropy, top-1 probability, depth | .462 | .407–.526 |
| All three student-side blocks | .494 | .440–.549 |
| Original A strength, magnitude of reversed C, signed teacher–student margin gap | .686 | .622–.743 |
| All blocks | .674 | .612–.731 |

In flipped vs still-negative cases the median signed teacher–student gap was 1.00 vs 0.50 logits, A force .086 vs .052, and reverse C magnitude .070 vs .089. Median frequency of the same candidate pair at other positions was 1.12% vs 1.07%; the smaller sampled-token count was 2 in both groups. The basic lexical code found no numeric candidate in this strict subset. It groups punctuation/LaTeX together; this is a coarse proxy and cannot establish claims about reasoning or mathematical knowledge.

Outside the grid, 20,925 comparisons have trajectory responses but no measured self-only step. For trajectory-positive as the endpoint, student-only AUC was .531 and instruction AUC was .695. These are different comparisons on the same trajectories.

As a post-hoc check, 413 of the 439 strict comparisons had both candidate IDs together in the student Top-16 elsewhere in the same trajectory. Average signed C logit force at those other positions had AUC .548. The flip rates were 126/258 with a positive donor force, 69/155 otherwise, and 16/26 without a recurrence. The direction uses the target teacher's preferred token, and excludes the target itself. These donor logits do not measure a parameter-mediated contribution.

Intervals resample prompts holding fitted out-of-fold predictions fixed. This is a single first batch enriched for locally wrong C instructions; the teacher-informed blocks include variables related to eligibility and the label orientation. There is no evidence here of a cheap deployable compensation selector. Dense leave-one-out effects do not establish the effects of simultaneous mass removal. A cross-student comparison would also change the initial margins, Jacobian, on-policy distribution or off-policy status, and eligible candidates.

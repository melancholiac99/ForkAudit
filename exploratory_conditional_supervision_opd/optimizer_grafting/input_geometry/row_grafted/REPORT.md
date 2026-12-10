# Does restoring the token-row budget change cross-position correction?

Full Gram redistributes a substantial fraction of output-head update energy on every recorded training step. On a separate frozen Base intervention, Full Gram increases the mean teacher-directed margin produced by other positions. Restoring the original row budgets increases the point estimate again, with an inconclusive paired difference versus Full Gram.

## Row budgets on the formal Full Gram trajectory

For the exact stored damped inverse and reconstructed clipped first moment at each step, compare the within-head distribution of squared parameter-update lengths across vocabulary rows. Total variation was 44.16% at step 1, 35.37% at step 26 and 37.74% at step 50. The median across steps was 37.77%, with a range of 34.85% to 44.16%. Each comparison uses the same history at that step. This measures the adaptive term on the Full Gram trajectory. The first-generation online trajectory may visit different states.

## Frozen intervention on Base

The 665 prespecified candidate pairs occupy 319 positions in 63 questions where the archived C signal locally favors the wrong candidate. Within each question, exclude all grid target positions and apply a head update using the remaining positions (127,612 donors overall). Match each question's three updates at full-vocabulary forward KL 0.00045920 on 256 fixed positions from 32 other questions. The maximum KL matching error was below 1.0e-10. Reconstructed local C instructions agreed with archive values within 7.4e-8. Each candidate's margin is the teacher-preferred token's logit minus the other token's logit. Compute question means first, then weight questions equally.

| Head update | Mean margin change | Fraction moving toward teacher |
|---|---:|---:|
| Grafting | +0.02773 | 55.87% |
| Full Gram | +0.05858 | 59.06% |
| Row-Grafted Geometry | +0.07521 | 59.96% |

| Contrast | Margin difference [paired 95% interval] | Positive fraction difference [pp] |
|---|---:|---:|
| Full minus Grafting | +0.03085 [0.00255, 0.06058] | +3.19 [−0.13, 6.79] |
| Row minus Full | +0.01663 [−0.01297, 0.04472] | +0.91 [−0.93, 3.21] |
| Row minus Grafting | +0.04748 [−0.00093, 0.09923] | +4.09 [0.07, 8.80] |

Row improved the question-mean margin over Full on 43/63 questions. With equal weights per candidate pair, the mean margins were 0.04559, 0.09051 and 0.12437. Intervals are pointwise, conditional on one checkpoint, one fixed fixture and the estimated KL scales. This diagnostic uses C supervision and same-trajectory donors; formal training uses A and multi-question updates. It does not identify the cause of a final AIME difference.

## Interpretation

The row budget is a material intervention and leaves Full Gram's within-row directions available. Full Gram itself strengthened the measured compensation compared with Grafting. These observations justify testing row protection as an incremental change. They give no evidence that a general loss of this form of compensation explains Full Gram's task score. A task-level comparison would require training the row-protected arm.

Reproduce with PROTOCOL.md, budgets.py, probe.py and summarize.py. The raw per-step and per-pair observations are in budgets.json and probe.json. The local checkout base was 503dd4ae42ddd7c3c71a273ee3754f05f7102ca5. The experiment is exploratory.

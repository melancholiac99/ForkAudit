# Online loss and final common-prefix loss

All five training runs have 50 logged updates. The common-prefix comparison freezes Base states, student Top-16 support and teacher advantages on 32 diagnostic questions. The primary endpoint is the negative clipped native A objective averaged over response positions within each question, then averaged over questions. Smaller loss is better.

## Online loss

![Per-step online losses](online.svg)

| Optimizer | 1 | 5 | 10 | 25 | 50 | Mean of 50 steps |
|---|---:|---:|---:|---:|---:|---:|
| AdamW | 0.261026 | 0.258110 | 0.253355 | 0.201894 | 0.110624 | 0.195937 |
| First-generation Grafting | 0.261026 | 0.189059 | 0.139715 | 0.065830 | 0.028595 | 0.088149 |
| Fixed fusion | 0.265128 | 0.191643 | 0.148455 | 0.068008 | 0.030373 | 0.092228 |
| Fusion + budget transfer | 0.265128 | 0.193670 | 0.145036 | 0.069685 | 0.032280 | 0.092215 |
| Full Gram head | 0.265128 | 0.183866 | 0.127927 | 0.059218 | 0.025375 | 0.081020 |

Online values use the driver field `opd/loss_token_mean`, the negative of `critic/advantages/mean_sum_over_k`. These values are measured on the generating run’s own rollout batch; the mean is an equal-step descriptive mean. The first-step values already differ between the two hardware/run cohorts.

## Absolute common-prefix loss

![Common-prefix checkpoints](fixed_prefix.svg)

| Step | AdamW | Grafting | Fixed fusion | Fusion + budget | Full Gram head |
|---:|---:|---:|---:|---:|---:|
| 5 | — | 0.253515 | — | — | 0.248387 |
| 10 | — | 0.239845 | — | — | 0.234582 |
| 25 | 0.251473 | 0.223434 | — | — | 0.218523 |
| 50 | 0.224512 | 0.209888 | 0.210518 | 0.210582 | 0.209584 |

Shared Base loss at step zero is **0.283252**. Each checkpoint loss subtracts its objective gain over Base from the same per-question Base loss. AdamW has retained steps 25 and 50. The two fusion arms were scored at their requested endpoint only. Connecting segments in the figure join observed checkpoints.

## Final paired loss differences

| Comparison | Mean loss difference | 95% question interval |
|---|---:|---:|
| adam-graft | +0.014624 | [+0.010643, +0.019872] |
| fixed-graft | +0.000631 | [+0.000353, +0.000990] |
| budget-graft | +0.000694 | [+0.000371, +0.001174] |
| budget-fixed | +0.000064 | [-0.000046, +0.000220] |

Intervals use the same 32 paired question indices and 10,000 percentile resamples with seed 42. The step-50 exported weights for AdamW and both fusion arms were hashed against their accepted task-evaluation receipts. First-generation and Full Gram scores come from the archived four-checkpoint learning curve. `fixed_prefix.csv` includes every scored question.

Both fusion endpoints have higher common-prefix loss than first-generation Grafting. Their recorded AIME macro point estimates are higher (36.53% and 38.47% versus 35.83%). This is an observed ranking reversal across these runs. The runs have one training seed each; neither this panel nor the online series estimates a causal conversion from loss to AIME points.

Run `online.py` on the experiment server to extract online metrics. Run `score_endpoint.py fixed budget` and `score_endpoint.py --adam-export PATH adam` to score final checkpoints. For AdamW, merge the original four FSDP shards at each retained step using its training backend; use `adam_midpoint.py PATH` for step 25 and the common Base origin. Run `summarize.py` and `report.py` on the archived observations to regenerate plots and tables.

# Long-response OPD: 50-step comparison

AdamW trained on two GPUs; Grafting on four. One run per arm. GPU-hours count logged optimizer steps only.

| Arm | Step | AIME24 | AIME25 | Macro | Online loss | Entropy | Preclip norm | Step GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 25 | 34.72% | 23.89% | 29.31% | 0.2298 | 0.7204 | 1.5886 | 1.9657 |
| AdamW | 50 | 33.06% | 25.00% | 29.03% | 0.1514 | 0.6590 | 0.9711 | 3.8260 |
| Grafting | 25 | 38.89% | 27.78% | 33.33% | 0.0966 | 0.5887 | 0.4552 | 2.7695 |
| Grafting | 50 | 41.11% | 29.72% | 35.42% | 0.0487 | 0.6496 | 0.2068 | 5.3927 |

Grafting minus AdamW, AIME Macro percentage points (paired by question, resampled within year; not a training-seed interval):
- Step 25: +4.03 pp, 95% interval [-0.14, +8.33].
- Step 50: +6.39 pp, 95% interval [+2.36, +10.56].

## Learning dynamics

Full-vocabulary entropy and KL below use the same 32 Base prefixes. Gain is the token-weighted improvement on the frozen clipped Top16 surrogate.

| Arm | Step | Entropy | KL to Base | Frozen gain | Interval gain / path length |
|---|---:|---:|---:|---:|---:|
| AdamW | 25 | 0.70794 | 0.01342 | 0.031247 | 0.042907 |
| AdamW | 50 | 0.70140 | 0.05328 | 0.053574 | 0.032723 |
| Grafting | 25 | 0.68055 | 0.17911 | 0.059075 | 0.096443 |
| Grafting | 50 | 0.73725 | 0.26355 | 0.069556 | 0.022309 |

[Online curves](dynamics/online.png) · [Per-step data](dynamics/online.csv) · [Compute and inference budgets](dynamics/efficiency.png) · [Metric definitions](dynamics/README.md).

The 50-step AIME difference is a single-run point estimate. The online trajectories and GPU counts differ; fixed-prefix measurements control the evaluation prefixes, not training randomness.

## Frozen batch-size replay

Batch64 Graft minus Adam: [0.016268330620803302, 0.014757440074004945, 0.01782204146745244]; batch128: [0.01636823778178928, 0.014832467476128451, 0.01794512987288644].
Interaction (128 minus 64): [9.990716098597754e-05, 6.9417079045479e-05, 0.0001306169427238548]. Grafting advantage grew on this Base draw; CIs resample held-out questions only.

See [online dynamics](dynamics/online.png), [compute and checkpoint efficiency](dynamics/efficiency.png) and [checkpoint measurements](dynamics/checkpoint_summary.json).

## Matched 32 / 64 / 128 trajectories

| Source size | AdamW gain | Grafting gain | Gap |
|---|---:|---:|---:|
| 32 | 0.009956 | 0.026001 | 0.016045 |
| 64 | 0.010238 | 0.026506 | 0.016268 |
| 128 | 0.010393 | 0.026761 | 0.016368 |

Change in gap, 64 minus 32: [0.0002234641500689554, 0.00015758405777822974, 0.000287628778971346]; 128 minus 64: [9.990716098597735e-05, 6.941707904547919e-05, 0.00013061694272385464].
Nested-split diagnostic; question bootstrap is conditional on this single trajectory bank.

## Cross-batch magnitude ranking

Borrowed minus random (estimate and paired 95% interval): [0.02168259600593513, 0.019922424145981922, 0.023518240554342956].
Borrowed minus original: [-5.461094510729985e-06, -1.3705325524824707e-05, 3.4203853443649222e-06]. Recovery: 0.9997481980757689.
Both swaps use the same held-out panel; inference is conditional on the split and random control.

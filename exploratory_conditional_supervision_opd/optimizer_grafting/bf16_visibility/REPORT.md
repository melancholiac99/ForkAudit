# BF16 weight visibility in first-generation Grafting

Five common-history comparisons use the stored AdamW candidate and the realized Grafting update. Steps after the first are on the Grafting trajectory. All calculations ran on CPU. Fields in weights.json.gz are [coordinates, FP32 changed, BF16 changed, FP32 squared displacement, FP32 squared displacement on visible coordinates, rounded/raw displacement dot, rounded squared displacement]. Arm order is AdamW then Grafting. The energy share describes where a coordinate crosses a threshold. The actual BF16 jump can overshoot or undershoot the master displacement.

| Step | Adam changed (%) | Graft changed (%) | Adam energy on visible coords (%) | Graft energy on visible coords (%) | Adam projected fraction | Graft projected fraction |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.7581 | 0.2614 | 1.023 | 23.622 | 0.0146 | 0.2656 |
| 5 | 0.7135 | 0.4286 | 1.208 | 25.824 | 0.0450 | 0.6134 |
| 10 | 0.6777 | 0.4091 | 1.279 | 25.563 | 0.0742 | 0.6946 |
| 25 | 0.6053 | 0.3867 | 1.290 | 21.437 | 0.1357 | 0.7508 |
| 50 | 0.4567 | 0.3285 | 1.130 | 13.395 | 0.1858 | 0.7321 |

## Finite native A objective improvement

Eight predefined held-out questions × 64 response positions, equal question weights. The same support and detached teacher advantages are used across all endpoint casts. The objective is evaluated on common prefixes. BF16 here changes only weight storage values; the forward is evaluated in FP32 for both conditions. This isolates weight rounding from activations and kernels. A positive paired interaction means that casting increased the measured Graft advantage. Intervals condition on these updates, with question resampling.

| Step | FP32 Adam | FP32 Graft | BF16 Adam | BF16 Graft | Change in Graft advantage [95% CI] |
|---:|---:|---:|---:|---:|---:|
| 1 | +0.01370747 | +0.02580194 | +0.00025297 | +0.01236381 | +0.00001637 [-0.00224481, +0.00243748] |
| 25 | +0.00154009 | +0.00189298 | +0.00044972 | +0.00228768 | +0.00148507 [+0.00111876, +0.00191000] |

## Held-out confirmation and full panel

The first eight questions were fixed before measuring. The other 24 questions use archived FP32 endpoint scores and fresh CPU weight-cast forwards with the same FP32 support and teacher advantages. At Base the master endpoint is exactly representable in BF16. The second checkpoint compares each arm to its corresponding pre-step baseline. The table combines all 32 questions, using CPU FP32 in the initial eight and historical FP32 in the other 24. The latter were selected for confirmation after inspecting the initial eight. Both groups share one update per checkpoint.

| Step | FP32 Adam | FP32 Graft | Rounded Adam | Rounded Graft | Interaction, remaining 24 [95% CI] | Interaction, all 32 [95% CI] |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.01597793 | 0.02980496 | 0.00029751 | 0.01473886 | +0.00081364 [-0.00067015, +0.00253142] | +0.00061432 [-0.00063771, +0.00197942] |
| 25 | 0.00170009 | 0.00204785 | 0.00047449 | 0.00222400 | +0.00137399 [+0.00114340, +0.00160605] | +0.00140176 [+0.00120630, +0.00160422] |

## Interpretation

Grafting changes fewer BF16 coordinates than the counterfactual AdamW candidate at all five steps. Those coordinates carry much more of its original update energy. At Base the FP32 learning advantage already exists and its absolute size changes little with rounding. On the step-25 Grafting state, nearest rounding enlarges the held-out advantage, including on the additional 24 questions. This directly supports a weight-precision interaction in the frozen objective. A second optimizer trajectory or a served-precision intervention during training would be needed to attribute downstream task outcomes.

Related evidence in RL post-training: [Nazemi et al.](https://arxiv.org/abs/2611.13545) and [Gao and Gao](https://arxiv.org/abs/2610.41073).

## Precision path

The formal actor log gives FP32 model/optimizer parameters. The FSDP implementation selects BF16 forward parameters with FP32 reduction by default (fsdp_workers.py lines 462–473). Hybrid-engine rollout synchronizes the state dict via per-tensor weights (lines 666–726), and sync vLLM is configured for BF16 with TP=1. Its loader writes the weights into destination tensors. Intermediate rollout device tensors were not captured. Independent final AIME evaluation uses a BF16 export.
At step 50 the evaluation export was checked directly against nearest-BF16 rounding of the realized master: 0 mismatches among 1777088000 parameters in 339 tensors.

Run audit.py weights, gzip -nc weights.json > weights.json.gz, audit.py forward, verify_export.py, base_holdout.py 1, base_holdout.py 25, report.py with CUDA_VISIBLE_DEVICES empty; see DECISIONS.md and inputs.sha256. Original snapshot manifests contain per-field SHA256 for each weight shard. No training, free generation or stochastic rounding was performed. The snapshot interaction cannot establish how much final task accuracy came from rounding.

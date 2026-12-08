# What does one precise teacher correction buy in an OPD trajectory?

Each entry measures a real AdamW first step from the same initial R1-Distill student. Each candidate pair is evaluated at its original training prefix. A and C use the same JustRL scores. The intervention changes one position's entire Top-16 advantage vector. In the trajectory experiment every other position uses C, including subsequent positions. The optimizer sees the original full-batch reduction coefficients without renormalizing the trajectory or the selected position.

## Does silence, distorted feedback, or precise feedback work best?

The outcome is the absolute difference from the teacher's conditional probability of its preferred token among the two candidates, in probability percentage points. This readout penalizes overshoot. Positive values in the table mean the comparison named in the row brings the student closer. Brackets are paired 95% intervals from 10,000 prompt-cluster resamples of the initial 64 prompts.

| Change in supervision | Locally reversed pairs | Aligned pairs at the same positions |
|---|---:|---:|
| Silence at target, train on other positions vs Base | +0.608 [+0.395, +0.834] | +1.395 [+1.234, +1.561] |
| Remove local C vs keep C | +0.049 [+0.025, +0.073] | -0.306 [-0.372, -0.255] |
| Give local A vs silence | +0.208 [+0.167, +0.256] | +0.362 [+0.309, +0.424] |
| Replace local C with A | +0.257 [+0.213, +0.307] | +0.056 [+0.026, +0.087] |
| Replace C with A when only the target trains | +6.454 [+5.665, +7.293] | +1.478 [+1.260, +1.701] |
| Precision gain in isolation minus gain with same-response C | +6.197 [+5.443, +6.994] | +1.423 [+1.220, +1.627] |

## Outcomes by arm

The primary group contains every locally reversed pair on the previous evenly spaced grid. The aligned group uses the same state selection. It describes other candidate contrasts at these particular states. It is neither an independent replication nor a representative sample of aligned positions.

| Population | Pairs | Positions | Prompts |
|---|---:|---:|---:|
| reversed | 665 | 319 | 63 |
| aligned | 1848 | 298 | 63 |

| Group | Arm | Absolute probability gap (pp) | Change in teacher-oriented log odds | Fraction of margins moving toward preferred candidate |
|---|---|---:|---:|---:|
| reversed | base | 17.399 | +0.000 [+0.000, +0.000] | 0.0% |
| reversed | corrupted | 16.841 | +0.016 [+0.005, +0.027] | 56.1% |
| reversed | full_A | 16.391 | +0.037 [+0.024, +0.050] | 62.7% |
| reversed | isolated_C | 19.153 | -0.099 [-0.128, -0.069] | 34.0% |
| reversed | missing | 16.792 | +0.019 [+0.009, +0.031] | 57.9% |
| reversed | isolated_A | 12.699 | +0.258 [+0.218, +0.301] | 80.2% |
| reversed | repaired | 16.584 | +0.028 [+0.017, +0.041] | 61.8% |
| aligned | base | 27.987 | +0.000 [+0.000, +0.000] | 0.0% |
| aligned | corrupted | 26.286 | +0.077 [+0.070, +0.085] | 77.7% |
| aligned | full_A | 25.979 | +0.090 [+0.082, +0.099] | 79.9% |
| aligned | isolated_C | 20.433 | +0.395 [+0.360, +0.431] | 89.2% |
| aligned | missing | 26.592 | +0.062 [+0.055, +0.069] | 74.5% |
| aligned | isolated_A | 18.955 | +0.460 [+0.424, +0.498] | 91.7% |
| aligned | repaired | 26.230 | +0.079 [+0.072, +0.087] | 78.3% |

## How broadly does the contrast hold?

| Group | Paired gap improvement | Fraction improved | Median (pp) | State-balanced mean (pp) |
|---|---|---:|---:|---:|
| reversed | Silence at target, train on other positions vs Base | 63.2% | +0.452 | +0.586 |
| reversed | Remove local C vs keep C | 63.2% | +0.024 | +0.046 |
| reversed | Give local A vs silence | 85.1% | +0.101 | +0.193 |
| reversed | Replace local C with A | 86.5% | +0.151 | +0.239 |
| reversed | Replace C with A when only the target trains | 86.2% | +5.167 | +6.034 |
| reversed | Precision gain in isolation minus gain with same-response C | 86.2% | +5.056 | +5.795 |
| aligned | Silence at target, train on other positions vs Base | 76.0% | +1.163 | +1.284 |
| aligned | Remove local C vs keep C | 11.6% | -0.159 | -0.284 |
| aligned | Give local A vs silence | 92.4% | +0.207 | +0.335 |
| aligned | Replace local C with A | 60.1% | +0.029 | +0.051 |
| aligned | Replace C with A when only the target trains | 61.4% | +0.907 | +1.850 |
| aligned | Precision gain in isolation minus gain with same-response C | 61.7% | +0.907 | +1.799 |

## Sensitivity to precision and initial error strength

These subsets reuse the previous experiment's definitions. The strong subset requires the wrong C gradient contrast to exceed 10% of A's positive contrast, with an absolute minimum of 1e-6.

| Subset | Pairs | Remove C vs keep C (pp) | Repair vs silence (pp) | Repair vs C in isolation (pp) |
|---|---:|---:|---:|---:|
| confirmed_fp32 | 645 | +0.054 [+0.030, +0.078] | +0.209 [+0.167, +0.258] | +6.574 [+5.761, +7.428] |
| strong_reversal | 594 | +0.059 [+0.034, +0.084] | +0.183 [+0.149, +0.220] | +6.239 [+5.491, +7.011] |

## Interpretation

On reversed pairs, other positions alone close some of the teacher gap. Restoring the distorted local vector gives back part of that gain, while the precise local vector adds a measurable benefit. Candidate pairs initially aligned with C at those same states show the opposite response to removing the local vector. A single position can therefore contain both helpful and harmful candidate distinctions. An all-or-none position label hides this structure.

The isolated precision contrast is much larger than the contextual contrast. Adding nearly an entire response also changes the relative weight of the edited position and the coordinatewise AdamW step. These comparisons establish a contextual marginal effect, not an estimate of the fraction of teacher information transmitted or the cost of dropping many positions jointly.

### Same-vector check (post hoc)

Among 298 positions with both candidate types, exactly 182 had both signs in the same optimizer counterfactual: removing that one local C vector helped the reversed pairs on average and hurt the aligned pairs on average. This occurred in 60 distinct prompts. This within-position check uses the archived paired outcomes; run python within_position.py before python report.py.

## Numerical checks, artifacts and limits

The 665 original reversed-pair identifiers agree exactly. Maximum deviations from the original C margin-change archive were 3.5e-05 for same-response C and 2.48e-05 for isolated C. A separate one-pass backward with the target advantage literally zeroed or overwritten by A reproduced the counterfactual margins on prompt 0, position 227, to 5.72e-06 log odds.

Four NVIDIA A800-SXM4-40GB workers. Maximum worker time 10.4 minutes, summed worker occupancy 0.56 GPU-hours, maximum allocated device memory 33.70 GiB. Figures cover primary scoring and exclude the independent sentinel validation.

The absolute gaps use real FP32 pre/post student margins and archived native teacher log odds. Native score precision can differ from FP32. The model and optimizer are reset for each arm. AdamW and gradient clipping act on each complete counterfactual gradient. The interaction measures the effect of background supervision for this optimizer configuration and includes its nonlinear response. It does not isolate a linear parameter kernel or establish why the 50-step models achieve similar benchmark scores.

For reproduction, restore the upstream artifacts identified in results.json, run bash run.sh in this directory, then python verify_direct.py, python summarize.py and python report.py in the same environment. The compressed paired_outcomes.npz contains column names, both initial signed local gradients and all raw oriented logit margins. Signed positive-margin movement and reduction in absolute teacher gap are distinct outcomes.

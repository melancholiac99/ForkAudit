# Practical OPD approximations in the student Jacobian spectrum

One frozen Base batch, 64 questions and 129,979 training positions. Results are out of prompt fold. Each axis is estimated on the other 32 prompts. All methods use identical prefixes, native reduction coefficients and the same FP32 model pair. The chosen support for normalized and tail-aware losses is the teacher's Top-4 over its entire vocabulary.

The reference for the main test is the analytic full-vocabulary reverse-KL ascent gradient at fixed prefixes. The historical Student Top-16 actor uses a different objective. A second table uses its gradient as the reference. All percentages in V1/V4/V8/A columns use the method's own squared error as denominator. A-axis and V8 energies overlap. The signs of individual Ritz vectors depend on their orientation.

## Reference gradient: full

| Test fold | Method | Error norm / reference | Total squared error | Absolute V8 error energy | V1 | V4 | V8 | A axis | Signed A-axis error |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | normalized | 35.65% | 0.180141 | 0.0186315 | 1.37% | 7.60% | 10.34% | 46.08% | -0.28812 |
| 1 | ta | 30.48% | 0.131623 | 0.0131645 | 2.66% | 5.99% | 10.00% | 39.55% | -0.22816 |
| 1 | st_recorded | 23.05% | 0.0753037 | 0.00106194 | 0.61% | 1.13% | 1.41% | 0.56% | +0.020472 |
| 1 | st_MC | 22.91% | 0.0745848 | 0.00212797 | 0.61% | 1.86% | 2.75% | 0.60% | +0.0023472 |
| 0 | normalized | 36.06% | 0.178937 | 0.0450213 | 0.73% | 5.89% | 25.16% | 50.77% | -0.30141 |
| 0 | ta | 29.41% | 0.118966 | 0.0291523 | 2.47% | 4.24% | 24.50% | 42.82% | -0.2257 |
| 0 | st_recorded | 23.58% | 0.0765198 | 0.00149271 | 0.00% | 0.06% | 1.95% | 0.44% | -0.018313 |
| 0 | st_MC | 22.18% | 0.0677375 | 0.00228025 | 0.65% | 1.66% | 3.35% | 0.37% | +0.0047235 |

## Reference gradient: historical_A

| Test fold | Method | Error norm / reference | Total squared error | Absolute V8 error energy | V1 | V4 | V8 | A axis | Signed A-axis error |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | full | 2.14% | 0.000648708 | 9.03797e-05 | 1.07% | 11.06% | 13.93% | 0.00% | +9.9628e-05 |
| 1 | normalized | 35.63% | 0.179984 | 0.0178899 | 1.23% | 7.02% | 9.94% | 46.09% | -0.28802 |
| 1 | ta | 30.53% | 0.132124 | 0.012599 | 2.42% | 5.36% | 9.54% | 39.37% | -0.22806 |
| 1 | st_recorded | 23.04% | 0.0752537 | 0.00119534 | 0.47% | 1.34% | 1.59% | 0.56% | +0.020571 |
| 1 | st_MC | 22.99% | 0.0751265 | 0.00220422 | 0.62% | 1.92% | 2.85% | 0.59% | +0.0024468 |
| 0 | full | 2.13% | 0.000621138 | 8.26716e-05 | 0.03% | 6.83% | 13.31% | 0.75% | +0.0021558 |
| 0 | normalized | 36.04% | 0.177912 | 0.0457273 | 0.76% | 5.48% | 25.70% | 50.34% | -0.29926 |
| 0 | ta | 29.43% | 0.118626 | 0.0299409 | 2.52% | 3.95% | 25.24% | 42.13% | -0.22355 |
| 0 | st_recorded | 23.67% | 0.0766958 | 0.00191252 | 0.01% | 0.18% | 2.49% | 0.34% | -0.016157 |
| 0 | st_MC | 22.42% | 0.0689191 | 0.00253379 | 0.65% | 1.87% | 3.66% | 0.40% | +0.0068793 |

## Tail-mass measurement after an actual independent AdamW step

Absolute mean probability of all tokens outside the original teacher Top-4. Deltas are percentage points on the same prefixes. These counterfactual steps are discarded after scoring.

| Test fold | Initial student tail | Teacher tail | Full change (pp) | Normalized change (pp) | TA change (pp) | TA reduction in absolute V8 error vs normalized |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6.971% | 5.985% | +0.0244 | +0.0386 | +0.0373 | 29.34% |
| 0 | 6.448% | 5.510% | +0.0216 | +0.0346 | +0.0325 | 35.25% |

## Evidence for the spectral prediction

The historical E−C error has 90.26–91.65% V8 coverage on these prompt splits. The matched-support test directly asks whether normalized Top-4 resembles that signature, whether tail aggregation reduces absolute V8 error, and whether the signed error on the historical A axis is an attenuation or an excess.

On test fold 0, V8 accounts for 25.16% of normalized error and 24.50% of TA error. The change in absolute V8 error energy is -35.2%. On the other fold’s positively oriented A axis, normalized and TA have signed errors -0.3014 and -0.2257. ST’s eight resamples average 3.35% V8 coverage (Monte Carlo SE 0.36%) and 0.37% A-axis coverage.

On test fold 1, V8 accounts for 10.34% of normalized error and 10.00% of TA error. The change in absolute V8 error energy is -29.3%. On the other fold’s positively oriented A axis, normalized and TA have signed errors -0.2881 and -0.2282. ST’s eight resamples average 2.75% V8 coverage (Monte Carlo SE 0.64%) and 0.60% A-axis coverage.


On both folds the normalized error is substantially less concentrated in V8 than E−C, while the ST error has little coverage in either space. TA lowers the absolute V8 squared error and the total squared error; the V8 fraction changes by less than one percentage point on each fold. The normalized error attenuates the historical A direction. The one-step tail increase is slightly smaller with TA on both folds and is positive even for exact full reverse KL. These results distinguish sampling noise from systematic truncation in this batch, but do not support a universal V8 drift explanation.


## Uncertainty and scope

ST recorded uses the actual historical sampled tokens with FP32 rescoring. ST MC is the arithmetic average of eight independently resampled frozen-prefix gradients. For both references, results.json contains Monte Carlo standard errors and ranges of all eight diagnostics. For mean-zero gradient noise the squared projection can remain large. The original single recorded draw is reported separately. Two cross-fit folds share one batch and student-teacher pair.

Four A800 GPUs. Distributed worker wall time through the last projection and optimizer probe was 8.7 minutes. Maximum recorded rank-0 allocated memory was 21.56 GiB. The historical fit's last Krylov iterations are reconstructed from the persisted left-coordinate vectors. Each test error projection uses a fit-fold JVP, calibrated right-vector lengths and the upstream Gram correction. fit0.json and fit1.json contain signed components. Replay checks cover historical A and C−A.

The fixed-prefix geometry measures the effect of the approximations for this same-family pair at initialization. The sign and magnitude of a 50-step capability effect require separate evidence. Real tail effects can depend on student–teacher gap, choice of support and training stage. The cited tail-aware method uses one aggregate event; it does not constrain relative probabilities within that event. [Tail-Aware Top-k OPD, §§3–4 and Appendix B](https://arxiv.org/html/2608.14728v1).

Run bash run.sh with the archived Base student_spectrum assets. Seeds, reference choices and promotion rules are in PROTOCOL.md and DECISIONS.md.

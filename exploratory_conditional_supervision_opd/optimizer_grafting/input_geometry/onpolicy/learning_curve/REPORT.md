# Full Gram and Grafting on common prefixes

![Paired learning curves](learning_curve.svg)

Each checkpoint is scored on the same 32 diagnostic questions and fixed Base prefixes. Each question has equal weight. The two models followed their own on-policy training trajectories. The Full Gram intervention changes only the output head. Both checkpoints use BF16-rounded weights for FP32 inference. The metrics measure change from the same Base reference.

## Native A objective gain

| Step | Grafting | Full Gram head | Full minus Grafting | Paired 95% interval |
|---:|---:|---:|---:|---:|
| 5 | 0.029737 | 0.034864 | +0.005127 | [+0.003234, +0.006988] |
| 10 | 0.043407 | 0.048669 | +0.005263 | [+0.003391, +0.007364] |
| 25 | 0.059818 | 0.064729 | +0.004911 | [+0.003388, +0.006732] |
| 50 | 0.073364 | 0.073667 | +0.000303 | [-0.000212, +0.000844] |

## Teacher KL reduction

| Step | Grafting | Full Gram head | Full minus Grafting | Paired 95% interval |
|---:|---:|---:|---:|---:|
| 5 | 0.142854 | 0.161535 | +0.018681 | [+0.016473, +0.020800] |
| 10 | 0.195519 | 0.227657 | +0.032137 | [+0.028987, +0.035299] |
| 25 | 0.273657 | 0.292663 | +0.019006 | [+0.015543, +0.022627] |
| 50 | 0.323723 | 0.324579 | +0.000856 | [-0.000536, +0.002413] |

## KL(Base || checkpoint)

| Step | Grafting | Full Gram head | Full minus Grafting | Paired 95% interval |
|---:|---:|---:|---:|---:|
| 5 | 0.021895 | 0.027031 | +0.005136 | [+0.004033, +0.006217] |
| 10 | 0.045317 | 0.071983 | +0.026666 | [+0.022064, +0.030933] |
| 25 | 0.142609 | 0.220554 | +0.077945 | [+0.065782, +0.088424] |
| 50 | 0.227469 | 0.277770 | +0.050301 | [+0.039507, +0.059503] |

Positive native A gain and teacher KL reduction indicate improvement. Base-to-checkpoint KL measures the magnitude of policy change. Pairing is by question and the percentile intervals use 10,000 resamples (seed 42). These pointwise intervals describe variation across this panel. Each method has one training trajectory. AIME and MATH scores require separate generation.

Run `python summarize.py` with NumPy and Matplotlib to rebuild the figure and tables. The four curve JSON files contain the per-question scores. The parent directory contains the scoring and training code.

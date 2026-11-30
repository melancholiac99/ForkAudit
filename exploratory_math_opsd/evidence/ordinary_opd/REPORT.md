# Ordinary OPD, single seed

| State | AIME24 accuracy | MATH-500 accuracy | AIME tokens | MATH tokens | Fixed KL(q‖p) | Teacher agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 51.94% | 73.70% | 16983 | 985 | 0.1290 | 93.0% |
| R@100 | 55.56% | 77.70% | 20006 | 3880 | — | — |
| OPD-FKL@100 | 58.89% | 73.90% | 19349 | 1264 | 0.0776 | 93.3% |
| OPD-FKL@200 | 53.61% | 74.90% | 19308 | 1262 | 0.0752 | 93.4% |
| OPD-RKL32@100 | 51.67% | 74.20% | 18737 | 1201 | 0.0989 | 93.3% |
| OPD-RKL32@200 | 55.00% | 73.20% | 18199 | 1192 | 0.0971 | 93.4% |

## aime24

- OPD-FKL@100 minus B: +6.94 pp [+0.56, +13.61].
- OPD-FKL@200 minus B: +1.67 pp [-3.61, +7.22].
- OPD-FKL@200 minus OPD-FKL@100: -5.28 pp [-11.11, +0.28].

OPD-FKL, @100 → @200: tokens per correct 32857 → 36015; cap 2.8% → 3.9%; missing 2.5% → 3.1%. Explicit wrong→right events 82 → 69, right→wrong 35 → 34. Difficulty-band accuracy changes in pp: hard -9.7, mid -8.3, easy +0.7.

- OPD-RKL32@100 minus B: -0.28 pp [-4.72, +4.44].
- OPD-RKL32@200 minus B: +3.06 pp [-2.22, +8.33].
- OPD-RKL32@200 minus OPD-RKL32@100: +3.33 pp [-2.51, +9.17].

OPD-RKL32, @100 → @200: tokens per correct 36266 → 33088; cap 1.9% → 2.8%; missing 1.7% → 2.2%. Explicit wrong→right events 75 → 87, right→wrong 40 → 41. Difficulty-band accuracy changes in pp: hard -2.1, mid +13.9, easy +3.5.

RKL32 minus FKL at @200: +1.39 pp [-2.50, +5.56].

## nonthinking

- OPD-FKL@100 minus B: +0.20 pp [-2.30, +2.70].
- OPD-FKL@200 minus B: +1.20 pp [-1.10, +3.60].
- OPD-FKL@200 minus OPD-FKL@100: +1.00 pp [-1.00, +3.00].

OPD-FKL, @100 → @200: tokens per correct 1710 → 1685; cap 1.0% → 0.6%; missing 1.0% → 0.5%. Explicit wrong→right events 18 → 11, right→wrong 4 → 2. Difficulty-band accuracy changes in pp: hard -3.2, mid +5.8, easy +1.1.

- OPD-RKL32@100 minus B: +0.50 pp [-2.00, +3.00].
- OPD-RKL32@200 minus B: -0.50 pp [-2.80, +1.90].
- OPD-RKL32@200 minus OPD-RKL32@100: -1.00 pp [-3.50, +1.60].

OPD-RKL32, @100 → @200: tokens per correct 1618 → 1628; cap 0.9% → 1.1%; missing 0.7% → 1.0%. Explicit wrong→right events 10 → 10, right→wrong 4 → 2. Difficulty-band accuracy changes in pp: hard -3.2, mid -3.2, easy +0.2.

RKL32 minus FKL at @200: -1.70 pp [-3.90, +0.40].

## Interpretation

- OPD-FKL, aime24: a sustained gain over B is unresolved; the point estimates rise then fall, with uncertainty in this pattern. Fixed-probe forward KL changes by -0.0024 and accuracy changes by -5.28 pp; closer teacher fit accompanies a lower accuracy estimate.
- OPD-FKL, nonthinking: a sustained gain over B is unresolved; the estimates do not show an early rise followed by a fall. Fixed-probe forward KL changes by -0.0024 and accuracy changes by +1.00 pp; fit and accuracy require separate readings.
- OPD-RKL32, aime24: a sustained gain over B is unresolved; the estimates do not show an early rise followed by a fall. Fixed-probe forward KL changes by -0.0018 and accuracy changes by +3.33 pp; fit and accuracy require separate readings.
- OPD-RKL32, nonthinking: a sustained gain over B is unresolved; the point estimates rise then fall, with uncertainty in this pattern. Fixed-probe forward KL changes by -0.0018 and accuracy changes by -1.00 pp; closer teacher fit accompanies a lower accuracy estimate.
- OPD-FKL@200, aime24: 7.8% of the token budget is spent on capped trajectories; 663,303 text tokens follow the first observable correct candidate, 4,246,552 belong to answers with no such candidate. Repeated equations comprise 6.9% of detected equations.
- OPD-RKL32@200, aime24: 5.9% of the token budget is spent on capped trajectories; 684,839 text tokens follow the first observable correct candidate, 3,919,697 belong to answers with no such candidate. Repeated equations comprise 7.6% of detected equations.
- OPD-FKL@200, nonthinking: 7.8% of the token budget is spent on capped trajectories; 10,362 text tokens follow the first observable correct candidate, 719,392 belong to answers with no such candidate. Repeated equations comprise 28.0% of detected equations.
- OPD-RKL32@200, nonthinking: 15.1% of the token budget is spent on capped trajectories; 9,416 text tokens follow the first observable correct candidate, 712,661 belong to answers with no such candidate. Repeated equations comprise 32.7% of detected equations.

Operational issue to investigate: the larger endpoint share of jointly capped and missing responses is 2.6% on aime24 (equal weight across arms). The question-level difficulty bands, answer timings and repetition counts in summary.json distinguish candidate explanations; these observations alone do not identify a causal training intervention.

Teacher fit is measured on the same 76,525 B-prefix positions. Accuracy intervals resample questions and do not capture training-seed variation. RKL32 differs from FKL in both KL direction and support; causal attribution to direction alone is unavailable. Budget curves recut existing answers. Repetition counts locate repeated text or equations; they do not establish that the reasoning is unproductive.

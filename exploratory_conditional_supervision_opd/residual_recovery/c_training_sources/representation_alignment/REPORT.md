# Does Base representation alignment predict same-trajectory correction?

For 439 candidate comparisons on 63 questions, self-only AdamW moved against the teacher. Adding the rest of that trajectory reversed 211. All results condition on the original Base first batch. The target is the observed reversal of the actual all-parameter step.

| Predictor | AUC and conditional 95% interval |
|---|---:|
| Local teacher-informed instruction strength | 0.6856 [0.6210, 0.7422] |
| Local + unweighted same-trajectory donor signal | 0.6849 [0.6236, 0.7411] |
| Local + unweighted + Base hidden-state kernel | 0.6863 [0.6263, 0.7404] |
| Local + unweighted + shuffled hidden-state kernel | 0.6873 [0.6254, 0.7424] |
| Raw representation-weighted donor score | 0.5620 [0.4936, 0.6304] |
| Raw unweighted donor score | 0.5672 [0.4979, 0.6365] |
| Raw shuffled score | 0.5725 [0.5090, 0.6333] |

Adding the real hidden-state readout to local instruction strength and unweighted donor supervision changes held-question AUC by **0.0014 [-0.0044, 0.0065]**. Compared to adding shuffled donor weights, the paired difference is **-0.0010 [-0.0083, 0.0072]**. The latter control uses one fixed within-trajectory permutation per target. All supervised estimates use the previous prompt-disjoint folds. Intervals jointly resample prompts for fixed out-of-fold predictions.

Of 276 comparisons with positive signed readout score, 140 actually flipped. Of 163 nonpositive comparisons, 71 flipped. Spearman correlation with the continuous actual trajectory-minus-self margin improvement is 0.028.

## Interpretation and reproduction

The Base final hidden state at the prediction index is computed in FP32 on CPU. The dot product of target and donor hidden states weights the donor's signed relative C advantage for the target tokens. This kernel follows algebraically from a final LM-head weight update. test_kernel.py checks its predicted margin change against autograd. The target position is excluded; if neither token appears at a donor, its contribution is zero. One candidate occurring suffices. Constant weighting controls for the unweighted donor content. Shuffling weights preserves their distribution while breaking which donor received each weight.

The mean prompt-level absolute discrepancy of centered Top-16 Base logits versus the archived native scoring was 0.0486 logits (maximum prompt mean 0.0620). Finite-precision execution differs. Per-comparison arrays in scores.npz include the original target row, question, measured outcome, continuous change, and columns [reverse C magnitude, A strength, teacher-minus-student margin, unweighted donor score, true kernel score, shuffled score].

The measure explicitly tests the trainable output head's relative-supervision channel. It omits mass adjustment, backbone updates and AdamW preconditioning. Candidate orientation requires the teacher and donor scores require archived C supervision. The experiment does not identify novel knowledge, causal changes in representation, cross-student universality or long-run learning effects. Run test_kernel.py, run.py and report.py with the historical environment, CPU, original capture and archived student weights; seeds are in PROTOCOL.md.

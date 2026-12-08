# Does donor learning help allocate exact pair repairs?

Frozen R1-Distill Base and JustRL, common C8 approximation. Eight disjoint donor trajectories, 56 cross-fitted target prompts, 112 teacher-blind choice positions, 639 exhaustively measured single repairs. Every policy buys two exact margins per target response and uses a real joint AdamW update from the same initial state.

## Common-panel outcome

All estimates are decreases in the absolute gap to the teacher’s two-candidate conditional probability, in percentage points. Each decision position and prompt has equal weight. Intervals are paired prompt resamples stratified by test fold and conditional on the shared donor set and trained selectors.

| Policy | Common panel, pp (95% CI) | Fold 0 | Fold 1 | Its selected pairs, pp | Other grid positions, pp |
|---|---:|---:|---:|---:|---:|
| Random | +0.0006 [-0.0043, +0.0065] | +0.0008 | +0.0004 | +0.0033 | -0.0000 |
| Probability | +0.0011 [-0.0042, +0.0066] | -0.0011 | +0.0032 | -0.0004 | +0.0000 |
| Cheap | +0.0045 [+0.0017, +0.0083] | +0.0043 | +0.0047 | +0.0120 | +0.0000 |
| Contextual | +0.0048 [+0.0017, +0.0087] | +0.0050 | +0.0046 | +0.0118 | +0.0000 |
| Oracle | +0.0146 [+0.0095, +0.0206] | +0.0160 | +0.0132 | +0.0290 | +0.0000 |

| Paired contrast | Common panel, pp (95% CI) | Fold 0 | Fold 1 | Identical choices out of 112 |
|---|---:|---:|---:|---:|
| Contextual-Cheap | +0.0003 [-0.0007, +0.0013] | +0.0007 | -0.0002 | 89 |
| Contextual-Probability | +0.0037 [-0.0018, +0.0094] | +0.0061 | +0.0014 | 36 |
| Cheap-Probability | +0.0035 [-0.0022, +0.0090] | +0.0054 | +0.0015 | 36 |
| Probability-Random | +0.0005 [-0.0042, +0.0050] | -0.0019 | +0.0028 | 31 |
| Cheap-Random | +0.0039 [-0.0024, +0.0096] | +0.0035 | +0.0043 | 36 |
| Oracle-Cheap | +0.0100 [+0.0058, +0.0154] | +0.0116 | +0.0085 | 31 |
| Oracle-Random | +0.0140 [+0.0099, +0.0184] | +0.0151 | +0.0128 | 24 |

For isolated single repairs, the measured oracle minus the exact uniform mean over eligible choices was +0.0064 [+0.0048, +0.0081] pp on the common panel. This separate diagnostic uses all 639 measured labels. The joint Random policy in the main table uses one preregistered allocation.


## Decision

The preregistered progression criterion was not met. Stop this selector without tuning or starting training.

Against Cheap, Contextual helped 9 prompts, hurt 10 and tied 37. The selected-pair column changes its evaluation population with each policy. The common panel includes collateral effects on the other candidates. Oracle ranks single interventions using actual outcomes and then measures their joint effect; it need not maximize the joint outcome.

## Execution and scope

Selection uses student-ranked candidate identities, probabilities and features nested across policies. Cheap already sees the available C reconstruction. Contextual adds the donor-only AdamW margin movement and its interaction with C; historical exact target teacher odds are excluded from its input. Each fit uses labels only from the opposite prompt fold. Every deployable selection was serialized and hashed before oracle choices and the joint interventions. The offline oracle-label pass enumerates every candidate, including held-out candidates; the selector has access only to its calibration labels. Test labels are used for retrospective validation.

The independent dense-advantage replay on one prespecified prompt per fold agreed to a maximum common-panel error of 0.000140335 pp. The same repaired pairs selected by two policies produced identical logits. Worker occupancy summed over all measurement phases: 0.72 GPU-hours on four A800 GPUs; maximum allocated memory 27.11 GiB. The reference implementation repeats the same donor gradient on workers for convenience. Acquiring the contextual feature requires a shared donor update and a scoring pass on the target prefixes.

This compares a fixed linear ranking rule, an eight-trajectory donor update, one initial model and two repairs per target. Weights start anew for every measurement. C8 carries teacher information in every arm, and sparse transmitted exact margins still use a dense teacher in this backend. Task accuracy, wall-clock training savings and the effects of deleting supervision at scale remain unmeasured.

## Reproduction

Run the local unittest suite and bash run.sh with the upstream c_training_sources model and frozen capture. deployable_choices.json contains out-of-fold picks and coefficients; locked_choices.json binds them by SHA-256 and adds the oracle. audit.npz stores all single-repair labels/features and the common grid panel's before/after improvement per policy. Row IDs orient each pair by zero-based student rank. prompt_results.csv and results.json reproduce all paired estimates. Source environment, prompt hashes, score hashes and reduction fingerprints are in the upstream inputs and environment manifests.

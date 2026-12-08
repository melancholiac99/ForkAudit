import json
from pathlib import Path

here=Path(__file__).resolve().parent
r=json.loads((here/'results.json').read_text())
def fmt(v):
    return f'{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]'
names={'local':'Local teacher-informed instruction strength','constant':'Local + unweighted same-trajectory donor signal',
       'representation':'Local + unweighted + Base hidden-state kernel','shuffled':'Local + unweighted + shuffled hidden-state kernel',
       'raw_rep':'Raw representation-weighted donor score','raw_constant':'Raw unweighted donor score','raw_shuffled':'Raw shuffled score'}
rows='\n'.join(f"| {name} | {fmt(r['auc'][k])} |" for k,name in names.items())
p=r['signed_score_positive']
(here/'REPORT.md').write_text(f"""# Does Base representation alignment predict same-trajectory correction?

For {r['n']} candidate comparisons on {r['prompts']} questions, self-only AdamW moved against the teacher. Adding the rest of that trajectory reversed {r['positive']}. All results condition on the original Base first batch. The target is the observed reversal of the actual all-parameter step.

| Predictor | AUC and conditional 95% interval |
|---|---:|
{rows}

Adding the real hidden-state readout to local instruction strength and unweighted donor supervision changes held-question AUC by **{fmt(r['representation_minus_constant'])}**. Compared to adding shuffled donor weights, the paired difference is **{fmt(r['representation_minus_shuffled'])}**. The latter control uses one fixed within-trajectory permutation per target. All supervised estimates use the previous prompt-disjoint folds. Intervals jointly resample prompts for fixed out-of-fold predictions.

Of {p} comparisons with positive signed readout score, {r['flipped_if_positive']} actually flipped. Of {r['n']-p} nonpositive comparisons, {r['flipped_if_nonpositive']} flipped. Spearman correlation with the continuous actual trajectory-minus-self margin improvement is {r['spearman_actual_increment']:.3f}.

## Interpretation and reproduction

The Base final hidden state at the prediction index is computed in FP32 on CPU. The dot product of target and donor hidden states weights the donor's signed relative C advantage for the target tokens. This kernel follows algebraically from a final LM-head weight update. test_kernel.py checks its predicted margin change against autograd. The target position is excluded; if neither token appears at a donor, its contribution is zero. One candidate occurring suffices. Constant weighting controls for the unweighted donor content. Shuffling weights preserves their distribution while breaking which donor received each weight.

The mean prompt-level absolute discrepancy of centered Top-16 Base logits versus the archived native scoring was {r['mean_abs_native_margin_centered']:.4f} logits (maximum prompt mean {r['max_prompt_mean_abs']:.4f}). Finite-precision execution differs. Per-comparison arrays in scores.npz include the original target row, question, measured outcome, continuous change, and columns [reverse C magnitude, A strength, teacher-minus-student margin, unweighted donor score, true kernel score, shuffled score].

The measure explicitly tests the trainable output head's relative-supervision channel. It omits mass adjustment, backbone updates and AdamW preconditioning. Candidate orientation requires the teacher and donor scores require archived C supervision. The experiment does not identify novel knowledge, causal changes in representation, cross-student universality or long-run learning effects. Run test_kernel.py, run.py and report.py with the historical environment, CPU, original capture and archived student weights; seeds are in PROTOCOL.md.
""")

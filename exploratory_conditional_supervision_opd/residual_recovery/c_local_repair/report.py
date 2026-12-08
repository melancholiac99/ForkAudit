import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def ci(value):
    lo, hi = value["ci95"]
    return f'{value["mean"]:+.3f} [{lo:+.3f}, {hi:+.3f}]'

def main():
    results=json.loads((HERE/"results.json").read_text())
    lines=["# What does one precise teacher correction buy in an OPD trajectory?", "",
           "Each entry measures a real AdamW first step from the same initial R1-Distill student. Each candidate pair is evaluated at its original training prefix. A and C use the same JustRL scores. The intervention changes one position's entire Top-16 advantage vector. In the trajectory experiment every other position uses C, including subsequent positions. The optimizer sees the original full-batch reduction coefficients without renormalizing the trajectory or the selected position.", "",
           "## Does silence, distorted feedback, or precise feedback work best?", "",
           "The outcome is the absolute difference from the teacher's conditional probability of its preferred token among the two candidates, in probability percentage points. This readout penalizes overshoot. Positive values in the table mean the comparison named in the row brings the student closer. Brackets are paired 95% intervals from 10,000 prompt-cluster resamples of the initial 64 prompts.","",
           "| Change in supervision | Locally reversed pairs | Aligned pairs at the same positions |",
           "|---|---:|---:|"]
    contrasts={"benefit_other_positions":"Silence at target, train on other positions vs Base",
               "cost_corrupted_vs_missing":"Remove local C vs keep C",
               "benefit_repaired_vs_missing":"Give local A vs silence",
               "benefit_repaired_vs_corrupted":"Replace local C with A",
               "benefit_precision_isolated":"Replace C with A when only the target trains",
               "interaction_isolated_minus_context":"Precision gain in isolation minus gain with same-response C"}
    for k, name in contrasts.items():
        lines.append(f'| {name} | '+ ' | '.join(ci(results[m]["differences"][k]) for m in ("reversed","aligned"))+' |')
    lines.extend(["","## Outcomes by arm","","The primary group contains every locally reversed pair on the previous evenly spaced grid. The aligned group uses the same state selection. It describes other candidate contrasts at these particular states. It is neither an independent replication nor a representative sample of aligned positions.","",
        "| Population | Pairs | Positions | Prompts |","|---|---:|---:|---:|"])
    for m in ("reversed","aligned"):
        r=results[m]
        lines.append(f'| {m} | {r["pairs"]} | {r["states"]} | {r["prompts"]} |')
    lines.extend(["","| Group | Arm | Absolute probability gap (pp) | Change in teacher-oriented log odds | Fraction of margins moving toward preferred candidate |",
        "|---|---|---:|---:|---:|"])
    for m in ("reversed","aligned"):
        for name,a in results[m]["arms"].items():
            lines.append(f'| {m} | {name} | {a["absolute_probability_gap"]["mean"]:.3f} | {ci(a["teacher_margin_change"])} | {a["fraction_positive_margin"]["mean"]:.1%} |')
    lines.extend(["","## How broadly does the contrast hold?","",
                  "| Group | Paired gap improvement | Fraction improved | Median (pp) | State-balanced mean (pp) |",
                  "|---|---|---:|---:|---:|"])
    for m in ("reversed","aligned"):
        for k,name in contrasts.items():
            d=results[m]["differences"][k]
            lines.append(f'| {m} | {name} | {d["fraction_positive"]:.1%} | {d["quantiles"][2]:+.3f} | {d["state_balanced"]:+.3f} |')
    lines.extend(["","## Sensitivity to precision and initial error strength","",
                  "These subsets reuse the previous experiment's definitions. The strong subset requires the wrong C gradient contrast to exceed 10% of A's positive contrast, with an absolute minimum of 1e-6.","",
                  "| Subset | Pairs | Remove C vs keep C (pp) | Repair vs silence (pp) | Repair vs C in isolation (pp) |",
                  "|---|---:|---:|---:|---:|"])
    for name,r in results["sensitivity"].items():
        d=r["differences"]
        lines.append(f'| {name} | {r["pairs"]} | {ci(d["cost_corrupted_vs_missing"])} | {ci(d["benefit_repaired_vs_missing"])} | {ci(d["benefit_precision_isolated"])} |')
    lines.extend(["","## Interpretation","",
        "On reversed pairs, other positions alone close some of the teacher gap. Restoring the distorted local vector gives back part of that gain, while the precise local vector adds a measurable benefit. Candidate pairs initially aligned with C at those same states show the opposite response to removing the local vector. A single position can therefore contain both helpful and harmful candidate distinctions. An all-or-none position label hides this structure.",
        "","The isolated precision contrast is much larger than the contextual contrast. Adding nearly an entire response also changes the relative weight of the edited position and the coordinatewise AdamW step. These comparisons establish a contextual marginal effect, not an estimate of the fraction of teacher information transmitted or the cost of dropping many positions jointly."])
    same=json.loads((HERE/"within_position.json").read_text())
    lines.extend(["","### Same-vector check (post hoc)","",
        f'Among {same["eligible_positions"]} positions with both candidate types, exactly {same["opposite_subgroup_means"]} had both signs in the same optimizer counterfactual: removing that one local C vector helped the reversed pairs on average and hurt the aligned pairs on average. This occurred in {same["prompts_with_opposite_means"]} distinct prompts. This within-position check uses the archived paired outcomes; run python within_position.py before python report.py.'])
    checks=results["validation"]
    direct=json.loads((HERE/"direct_check.json").read_text())
    errors=[direct["checks"][arm]["max_absolute_margin_error"] for arm in ("missing","repaired")]
    receipts=results["worker_receipts"]
    lines.extend(["","## Numerical checks, artifacts and limits","",
        f'The 665 original reversed-pair identifiers agree exactly. Maximum deviations from the original C margin-change archive were {checks["same_C"]["max"]:.3g} for same-response C and {checks["self_C"]["max"]:.3g} for isolated C. A separate one-pass backward with the target advantage literally zeroed or overwritten by A reproduced the counterfactual margins on prompt 0, position {direct["position"]}, to {max(errors):.3g} log odds.',
        "",f'Four {receipts[0]["gpu"]} workers. Maximum worker time {max(r["seconds"] for r in receipts)/60:.1f} minutes, summed worker occupancy {sum(r["seconds"] for r in receipts)/3600:.2f} GPU-hours, maximum allocated device memory {max(r["peak_bytes"] for r in receipts)/1024**3:.2f} GiB. Figures cover primary scoring and exclude the independent sentinel validation.',
        "","The absolute gaps use real FP32 pre/post student margins and archived native teacher log odds. Native score precision can differ from FP32. The model and optimizer are reset for each arm. AdamW and gradient clipping act on each complete counterfactual gradient. The interaction measures the effect of background supervision for this optimizer configuration and includes its nonlinear response. It does not isolate a linear parameter kernel or establish why the 50-step models achieve similar benchmark scores.",
        "","For reproduction, restore the upstream artifacts identified in results.json, run bash run.sh in this directory, then python verify_direct.py, python summarize.py and python report.py in the same environment. The compressed paired_outcomes.npz contains column names, both initial signed local gradients and all raw oriented logit margins. Signed positive-margin movement and reduction in absolute teacher gap are distinct outcomes."])
    (HERE/"REPORT.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    main()

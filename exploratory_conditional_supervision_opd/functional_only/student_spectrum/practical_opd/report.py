"""Derive energy fractions from absolute energies and preserve replicate uncertainty."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def vals(item):
    e=item["error2"]
    return [item["relative_norm"],e,item["projected2"]["8"],
            *(item["projected2"][str(k)]/e if e else 0 for k in (1,4,8)),
            item["A_axis2"]/e if e else 0,item["signed_A_axis_difference"]]

def main():
    folds=[json.loads((HERE/f"fit{i}.json").read_text()) for i in (0,1)]
    result={"folds":folds,"comparisons":[],"projection_uncertainty":[]}
    lines=["# Practical OPD approximations in the student Jacobian spectrum","",
           "One frozen Base batch, 64 questions and 129,979 training positions. Results are out of prompt fold. Each axis is estimated on the other 32 prompts. All methods use identical prefixes, native reduction coefficients and the same FP32 model pair. The chosen support for normalized and tail-aware losses is the teacher's Top-4 over its entire vocabulary.","",
           "The reference for the main test is the analytic full-vocabulary reverse-KL ascent gradient at fixed prefixes. The historical Student Top-16 actor uses a different objective. A second table uses its gradient as the reference. All percentages in V1/V4/V8/A columns use the method's own squared error as denominator. A-axis and V8 energies overlap. The signs of individual Ritz vectors depend on their orientation.",""]
    for ref in ("full","historical_A"):
        lines.extend([f"## Reference gradient: {ref}","",
            "| Test fold | Method | Error norm / reference | Total squared error | Absolute V8 error energy | V1 | V4 | V8 | A axis | Signed A-axis error |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for fold in folds:
            d=fold["methods"]
            names=["normalized","ta","st_recorded","st_MC"]
            if ref=="historical_A":
                names=["full"]+names
            for name in names:
                if name=="st_MC":
                    arms=[d[f"st_{i}"][ref] for i in range(8)]
                    v=np.mean([vals(a) for a in arms],0)
                    arr=np.array([vals(a) for a in arms])
                    result["projection_uncertainty"].append(dict(ref=ref,test=fold["test"],keys=["relative_error","total_energy","V8_energy","V1_fraction","V4_fraction","V8_fraction","A_fraction","signed_A"],
                        mean=v.tolist(),mc_se=(arr.std(0,ddof=1)/np.sqrt(8)).tolist(),min=arr.min(0).tolist(),max=arr.max(0).tolist()))
                else:
                    v=vals(d[name][ref])
                lines.append(f'| {fold["test"]} | {name} | {v[0]:.2%} | {v[1]:.6g} | {v[2]:.6g} | {v[3]:.2%} | {v[4]:.2%} | {v[5]:.2%} | {v[6]:.2%} | {v[7]:+.5g} |')
        lines.append("")
    lines.extend(["## Tail-mass measurement after an actual independent AdamW step","",
        "Absolute mean probability of all tokens outside the original teacher Top-4. Deltas are percentage points on the same prefixes. These counterfactual steps are discarded after scoring.","",
        "| Test fold | Initial student tail | Teacher tail | Full change (pp) | Normalized change (pp) | TA change (pp) | TA reduction in absolute V8 error vs normalized |",
        "|---:|---:|---:|---:|---:|---:|---:|"])
    for f in folds:
        d=f["methods"]
        reduction=1-d["ta"]["full"]["projected2"]["8"]/d["normalized"]["full"]["projected2"]["8"]
        t=d["full"]["tail_probe"]
        changes=[100*d[m]["tail_probe"]["actual_adamw_tail_change"] for m in ("full","normalized","ta")]
        result["comparisons"].append(dict(test_fold=f["test"],v8_relative_reduction=reduction,
                    actual_step_tail_change_pp=dict(zip(("full","normalized","ta"),changes))))
        lines.append(f'| {f["test"]} | {t["base_tail"]:.3%} | {t["teacher_tail"]:.3%} | {changes[0]:+.4f} | {changes[1]:+.4f} | {changes[2]:+.4f} | {reduction:.2%} |')
    lines.extend(["","## Evidence for the spectral prediction","",
        "The historical E−C error has 90.26–91.65% V8 coverage on these prompt splits. The matched-support test directly asks whether normalized Top-4 resembles that signature, whether tail aggregation reduces absolute V8 error, and whether the signed error on the historical A axis is an attenuation or an excess.",""])
    for fold in sorted(folds,key=lambda x:x["test"]):
        d=fold["methods"]
        n=d["normalized"]["full"]
        t=d["ta"]["full"]
        st=np.array([vals(d[f"st_{i}"]["full"]) for i in range(8)])
        lines.append(f'On test fold {fold["test"]}, V8 accounts for {n["projected2"]["8"]/n["error2"]:.2%} of normalized error and {t["projected2"]["8"]/t["error2"]:.2%} of TA error. The change in absolute V8 error energy is {t["projected2"]["8"]/n["projected2"]["8"]-1:+.1%}. On the other fold’s positively oriented A axis, normalized and TA have signed errors {n["signed_A_axis_difference"]:+.4f} and {t["signed_A_axis_difference"]:+.4f}. ST’s eight resamples average {st[:,5].mean():.2%} V8 coverage (Monte Carlo SE {st[:,5].std(ddof=1)/len(st)**.5:.2%}) and {st[:,6].mean():.2%} A-axis coverage.')
        lines.append("")
    lines.extend(["","On both folds the normalized error is substantially less concentrated in V8 than E−C, while the ST error has little coverage in either space. TA lowers the absolute V8 squared error and the total squared error; the V8 fraction changes by less than one percentage point on each fold. The normalized error attenuates the historical A direction. The one-step tail increase is slightly smaller with TA on both folds and is positive even for exact full reverse KL. These results distinguish sampling noise from systematic truncation in this batch, but do not support a universal V8 drift explanation.",""])
    lines.extend(["","## Uncertainty and scope","",
            "ST recorded uses the actual historical sampled tokens with FP32 rescoring. ST MC is the arithmetic average of eight independently resampled frozen-prefix gradients. For both references, results.json contains Monte Carlo standard errors and ranges of all eight diagnostics. For mean-zero gradient noise the squared projection can remain large. The original single recorded draw is reported separately. Two cross-fit folds share one batch and student-teacher pair.",
            "",f"Four A800 GPUs. Distributed worker wall time through the last projection and optimizer probe was {folds[-1]['elapsed']/60:.1f} minutes. Maximum recorded rank-0 allocated memory was {max(f['peak_bytes'] for f in folds)/1024**3:.2f} GiB. The historical fit's last Krylov iterations are reconstructed from the persisted left-coordinate vectors. Each test error projection uses a fit-fold JVP, calibrated right-vector lengths and the upstream Gram correction. fit0.json and fit1.json contain signed components. Replay checks cover historical A and C−A.",
            "","The fixed-prefix geometry measures the effect of the approximations for this same-family pair at initialization. The sign and magnitude of a 50-step capability effect require separate evidence. Real tail effects can depend on student–teacher gap, choice of support and training stage. The cited tail-aware method uses one aggregate event; it does not constrain relative probabilities within that event. [Tail-Aware Top-k OPD, §§3–4 and Appendix B](https://arxiv.org/html/2608.14728v1).","",
            "Run bash run.sh with the archived Base student_spectrum assets. Seeds, reference choices and promotion rules are in PROTOCOL.md and DECISIONS.md."])
    result["config"]=dict(k=4,seeds=list(range(84200,84208)),archive="student_spectrum/ca_fold{0,1}.json",
                          source_commit="b639078ed80042e0bcd0035b22b6d01b4ac3634b",
                          model_sha256={k:hashlib.file_digest(open(Path('/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd')/k/'model.safetensors','rb'),'sha256').hexdigest() for k in ('student','teacher')})
    (HERE/"REPORT.md").write_text("\n".join(lines)+"\n")
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()

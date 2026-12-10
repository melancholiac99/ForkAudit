"""Summarize full-parameter visibility and the conditional paired interaction."""
import gzip
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
load=lambda name:json.loads((HERE/name).read_text())


def main():
    with gzip.open(HERE/'weights.json.gz','rt') as raw:
        w=json.load(raw)
    f=load('forward.json')
    e=load('export.json')
    lines=['# BF16 weight visibility in first-generation Grafting','',
           'Five common-history comparisons use the stored AdamW candidate and the realized Grafting update. Steps after the first are on the Grafting trajectory. All calculations ran on CPU. Fields in weights.json.gz are [coordinates, FP32 changed, BF16 changed, FP32 squared displacement, FP32 squared displacement on visible coordinates, rounded/raw displacement dot, rounded squared displacement]. Arm order is AdamW then Grafting. The energy share describes where a coordinate crosses a threshold. The actual BF16 jump can overshoot or undershoot the master displacement.',
           '', '| Step | Adam changed (%) | Graft changed (%) | Adam energy on visible coords (%) | Graft energy on visible coords (%) | Adam projected fraction | Graft projected fraction |',
           '|---:|---:|---:|---:|---:|---:|---:|']
    for step,rec in w.items():
        a,g=rec['total']
        lines.append(f'| {step} | {100*a[2]/a[0]:.4f} | {100*g[2]/g[0]:.4f} | {100*a[4]/a[3]:.3f} | {100*g[4]/g[3]:.3f} | {a[5]/a[3]:.4f} | {g[5]/g[3]:.4f} |')
    lines+=['','## Finite native A objective improvement','','Eight predefined held-out questions × 64 response positions, equal question weights. The same support and detached teacher advantages are used across all endpoint casts. The objective is evaluated on common prefixes. BF16 here changes only weight storage values; the forward is evaluated in FP32 for both conditions. This isolates weight rounding from activations and kernels. A positive paired interaction means that casting increased the measured Graft advantage. Intervals condition on these updates, with question resampling.',
            '', '| Step | FP32 Adam | FP32 Graft | BF16 Adam | BF16 Graft | Change in Graft advantage [95% CI] |','|---:|---:|---:|---:|---:|---:|']
    for step,r in f.items():
        s=r['estimates']; v=[s[x]['mean'] for x in ('fp32_adam','fp32_graft','bf16_adam','bf16_graft','interaction')]
        lines.append('| '+step+' | '+' | '.join(f'{x:+.8f}' for x in v)+f' [{s["interaction"]["ci"][0]:+.8f}, {s["interaction"]["ci"][1]:+.8f}] |')
    lines+=['','## Held-out confirmation and full panel','',
            'The first eight questions were fixed before measuring. The other 24 questions use archived FP32 endpoint scores and fresh CPU weight-cast forwards with the same FP32 support and teacher advantages. At Base the master endpoint is exactly representable in BF16. The second checkpoint compares each arm to its corresponding pre-step baseline. The table combines all 32 questions, using CPU FP32 in the initial eight and historical FP32 in the other 24. The latter were selected for confirmation after inspecting the initial eight. Both groups share one update per checkpoint.',
            '', '| Step | FP32 Adam | FP32 Graft | Rounded Adam | Rounded Graft | Interaction, remaining 24 [95% CI] | Interaction, all 32 [95% CI] |','|---:|---:|---:|---:|---:|---:|---:|']
    panel_ids=json.loads((HERE.parent/'fusion/panel.json').read_text())['questions']
    for step,file in [('1','base_holdout.json'),('25','mid_holdout.json')]:
        hold=load(file)
        rest=[panel_ids.index(q) for q in hold['qids']]
        assert len(set(rest))==24 and set(hold['qids']).isdisjoint(f[step]['qids'])
        ref=json.loads((HERE.parent/'fusion'/f'step{step}.json').read_text())['arms']
        means=[]
        for prec in ('fp32','bf16'):
            for arm,key in [('adam','1.0'),('graft','0.0')]:
                initial=f[step]['estimates'][prec+'_'+arm]['mean']
                more=hold['bf16_'+arm] if prec=='bf16' else [ref[key]['finite'][k] for k in rest]
                means.append((8*initial+sum(more))/32)
        def ci(x):
            return f'{x["mean"]:+.8f} [{x["ci"][0]:+.8f}, {x["ci"][1]:+.8f}]'
        assert abs(means[3]-means[2]-means[1]+means[0]-hold['interaction32']['mean'])<1e-10
        lines.append('| '+step+' | '+' | '.join(f'{x:.8f}' for x in means)+' | '+ci(hold['interaction24'])+' | '+ci(hold['interaction32'])+' |')
    lines+=['','## Interpretation','',
            'Grafting changes fewer BF16 coordinates than the counterfactual AdamW candidate at all five steps. Those coordinates carry much more of its original update energy. At Base the FP32 learning advantage already exists and its absolute size changes little with rounding. On the step-25 Grafting state, nearest rounding enlarges the held-out advantage, including on the additional 24 questions. This directly supports a weight-precision interaction in the frozen objective. A second optimizer trajectory or a served-precision intervention during training would be needed to attribute downstream task outcomes.',
            '', 'Related evidence in RL post-training: [Nazemi et al.](https://arxiv.org/abs/2611.13545) and [Gao and Gao](https://arxiv.org/abs/2610.41073).']
    lines+=['','## Precision path' ,'',
            'The formal actor log gives FP32 model/optimizer parameters. The FSDP implementation selects BF16 forward parameters with FP32 reduction by default (fsdp_workers.py lines 462–473). Hybrid-engine rollout synchronizes the state dict via per-tensor weights (lines 666–726), and sync vLLM is configured for BF16 with TP=1. Its loader writes the weights into destination tensors. Intermediate rollout device tensors were not captured. Independent final AIME evaluation uses a BF16 export.',
            f'At step 50 the evaluation export was checked directly against nearest-BF16 rounding of the realized master: {e["mismatches"]} mismatches among {e["coordinates"]} parameters in {e["tensors"]} tensors.',
            '', 'Run audit.py weights, gzip -nc weights.json > weights.json.gz, audit.py forward, verify_export.py, base_holdout.py 1, base_holdout.py 25, report.py with CUDA_VISIBLE_DEVICES empty; see DECISIONS.md and inputs.sha256. Original snapshot manifests contain per-field SHA256 for each weight shard. No training, free generation or stochastic rounding was performed. The snapshot interaction cannot establish how much final task accuracy came from rounding.','']
    (HERE/'REPORT.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()

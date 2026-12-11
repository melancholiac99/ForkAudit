"""Summarize completed optimizer steps without touching training workers."""
import csv
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = Path('/mnt/data5/ForkAudit/long-response')
def records(path):
    with path.open('rb') as f:
        return [json.loads(line) for line in f if line.endswith(b'\n')]

def main():
    rows=[]
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    for arm,folder,gpus in [('AdamW','adam25',2),('Grafting','graft50',4)]:
        root=ROOT/folder
        lens={x['step']:x['lengths'] for x in records(root/'lengths.jsonl')}
        tokens=clipped=hours=distance=0
        arm_rows=[]
        for i,x in enumerate(records(root/'driver.jsonl'),1):
            d=x['data']; assert i==x['step']
            lengths=lens[i]; n=sum(lengths)
            assert len(lengths)==64 and n==d['selfrl/response_tokens']
            grad=d['actor/grad_norm']; move=d['selfrl/parameter_move_l2']
            tokens+=n; clipped+=grad>1.; distance+=move
            sec=d['timing_s/step']; hours+=gpus*sec/3600
            arm_rows.append(dict(arm=arm,step=i,entropy=d['actor/entropy'],grad_norm=grad,
                                 clip_scale=min(1.,1/(grad+1e-6)),clipped_step_fraction=clipped/i,
                                 displacement=move,path_length=distance,online_loss=d['opd/loss_token_mean'],
                                 response_tokens=n,cumulative_tokens=tokens,step_seconds=sec,
                                 step_gpu_hours_cumulative=hours,mean_length=n/64,
                                 hit_cap=sum(v==8192 for v in lengths)/64,
                                 natural_eos=d['selfrl/natural_eos'],cap_without_eos=d['selfrl/cap_without_eos'],
                                 logged_peak_allocated_GiB=d['selfrl/peak_allocated_bytes']/2**30))
        rows.extend(arm_rows)
        for ax,key in zip(axes.flat,['entropy','grad_norm','displacement','mean_length']):
            ax.plot([r['step'] for r in arm_rows],[r[key] for r in arm_rows],label=arm)
            ax.set(xlabel='Training step',ylabel=key)
    for ax in axes.flat: ax.legend()
    fig.tight_layout()
    fig.savefig(HERE/'online.tmp.png',dpi=150);plt.close(fig)
    os.replace(HERE/'online.tmp.png',HERE/'online.png')
    with (HERE/'online.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    os.replace(HERE/'online.tmp',HERE/'online.csv')
if __name__=='__main__': main()

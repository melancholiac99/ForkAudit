"""Measure teacher regret on the frozen ordinary OPD prefixes, without generation."""
import argparse
import gzip
import hashlib
import json
from itertools import groupby
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / 'opd_dpc_probe'
ROOT = Path('/mnt/data/ForkAudit/math-opsd')
TEACHER = Path('/mnt/data3/ForkAudit/models/Qwen3-8B')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def quantiles(values):
    return dict(zip(('p0','p10','p25','p50','p75','p90','p95','p99','p100'),
                    np.percentile(values, [0,10,25,50,75,90,95,99,100]).tolist())) if len(values) else {}


def summarize(rows):
    all_gaps = np.concatenate([g for _,g in rows])
    result = dict(positions=len(all_gaps), trajectories=len(rows), regret_nats=quantiles(all_gaps), thresholds={})
    for tau in (2.,3.):
        first, kept, lengths = [], [], []
        for _, gaps in rows:
            hits = np.flatnonzero(gaps > tau)
            if len(hits):
                first.append(int(hits[0])+1)
            kept.append(int(hits[0]) if len(hits) else len(gaps))
            lengths.append(len(gaps))
        result['thresholds'][str(tau)] = dict(triggered=len(first), never_triggered=len(rows)-len(first),
            first_position_1based_triggered_only=quantiles(first), retained_tokens=sum(kept),
            pooled_strict_prefix_fraction=sum(kept)/sum(lengths),
            mean_trajectory_prefix_fraction=float(np.mean(np.asarray(kept)/lengths)))
    return result


def main():
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    cfg = json.loads((SOURCE/'config.json').read_text())
    dp = SOURCE/'per_position.jsonl.gz'
    assert digest(dp)==json.loads((SOURCE/'results.json').read_text())['per_position_sha256']
    chosen=set(cfg['ids'])
    data={}
    for name,expected in cfg['archives'].items():
        p=ROOT/'run/P-projector'/name
        assert digest(p)==expected
        for i,prompt,_,answer in torch.load(p,weights_only=True,map_location='cpu'):
            if i in chosen:
                assert i not in data
                data[i]=(prompt,answer)
    with gzip.open(dp,'rt') as f:
        ids=[]
        for i,group in groupby(map(json.loads,f),key=lambda v:v['task']):
            records=list(group)
            ids.append(i)
            assert [x['position'] for x in records]==list(range(len(records)))
            assert [x['token'] for x in records]==data[i][1]
    assert ids==cfg['ids'] and sum(len(v[1]) for v in data.values())==76525
    print('Verified all 100 trajectories and 76525 aligned answer token IDs.',flush=True)
    if args.verify_only:return
    from transformers import AutoModelForCausalLM
    assert torch.cuda.is_available()
    for name,h in cfg['teacher_sha256'].items():assert digest(TEACHER/name)==h
    model=AutoModelForCausalLM.from_pretrained(TEACHER,local_files_only=True,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    rows=[]
    with torch.inference_mode():
        for i in ids:
            prompt,answer=data[i]
            t=torch.tensor([prompt+answer],device='cuda')
            h=model.model(t,use_cache=False).last_hidden_state[0,len(prompt)-1:-1]
            y=t[0,len(prompt):]
            parts=[]
            for j in range(0,len(y),32):
                logits=model.lm_head(h[j:j+32]).float()
                actual=logits.gather(1,y[j:j+32,None]).squeeze(1)
                parts.append(((logits.amax(-1)-actual)/cfg['temperature']).cpu().numpy())
            gaps=np.concatenate(parts)
            assert len(gaps)==len(y) and np.isfinite(gaps).all() and np.all(gaps>=0)
            rows.append((i,gaps))
    np.savez_compressed(HERE/'regret.npz',**{str(i):g for i,g in rows})
    (HERE/'results.json').write_text(json.dumps(summarize(rows),indent=2)+'\n')


if __name__=='__main__':
    main()

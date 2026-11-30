"""Run test_gradient.py, then run this file using the archived math-opsd environment."""
import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = Path('/mnt/data/ForkAudit/math-opsd')
CAPS = (.05, .1, .2)
SEED = 20261130
TOL = 2e-6


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def gradients(g, cap):
    maximum = g.abs().amax(-1, keepdim=True)
    scale = g * (cap / maximum.clamp_min(cap))
    pos = g.clamp(0, cap)
    neg = (-g).clamp(0, cap)
    sp, sn = pos.sum(-1, keepdim=True), neg.sum(-1, keepdim=True)
    mass = torch.minimum(sp, sn)
    tiny = torch.finfo(g.dtype).tiny
    limited = pos * (mass / sp.clamp_min(tiny)) - neg * (mass / sn.clamp_min(tiny))
    # Below the cap both transforms are the identity analytically. Avoid amplifying
    # FP32 mass imbalance when subtracting two almost identical softmax rows.
    return scale, torch.where(maximum <= cap, g, limited)


def describe(x):
    if not len(x):
        return None
    return dict(mean=float(x.mean()), **dict(zip(('p10','median','p90'), np.quantile(x,[.1,.5,.9]).tolist())))


def summarize(rows, total_l1):
    x = np.asarray(rows, dtype=np.float64)
    entropy, l1, peak, c2 = x.T[:4]
    nz = l1 > 0
    out = dict(positions=len(x), entropy_range=[entropy.min(),entropy.max()],
               raw_l1_share=l1.sum()/total_l1, c2=describe(c2[nz]),
               c2_above={str(k):float((c2[nz]>k).mean()) for k in (.9,.95,.99)} if nz.any() else {})
    for j,c in enumerate(CAPS):
        sc,dp,cos = x.T[4+3*j:7+3*j]
        trig = peak > float(np.float32(c))
        rho = dp[trig]/sc[trig]
        cor = None
        if len(rho)>1 and np.ptp(rho)>0 and np.ptp(c2[trig])>0:
            cor = float(spearmanr(c2[trig],rho).statistic)
        out[str(c)] = dict(trigger_fraction=trig.mean(),trigger_raw_l1_share=l1[trig].sum()/l1.sum() if nz.any() else None,
                           triggered_positions=int(trig.sum()),rho_trigger=describe(rho),
                           rho_above={str(k):float((rho>k).mean()) for k in (1.1,1.3,1.5,2)} if len(rho) else {},
                           rho_global=dp.sum()/sc.sum() if nz.any() else None,
                           dpc_retained=dp.sum()/l1.sum() if nz.any() else None,
                           scale_retained=sc.sum()/l1.sum() if nz.any() else None,
                           cosine_nonzero=describe(cos[nz]),cosine_trigger=describe(cos[trig]),
                           c2_rho_trigger_spearman=cor)
    return out


def position_stats(student_logits, teacher_logits):
    lp = (student_logits.float()/1.1).log_softmax(-1)
    p = lp.exp()
    q = (teacher_logits.float()/1.1).softmax(-1)
    g = q-p
    a = g.abs()
    l1 = a.sum(-1)
    largest = a.topk(2).values
    fields = [-(p*lp).sum(-1),l1,largest[:,0],largest.sum(-1)/l1.clamp_min(1e-38)]
    for cap in CAPS:
        sc, dp = gradients(g,cap)
        norm = sc.norm(dim=-1)*dp.norm(dim=-1)
        cos = (sc*dp).sum(-1)/norm.clamp_min(1e-38)
        cos = torch.where((largest[:,0] <= cap) & (l1 > 0), 1., cos)
        fields.extend([sc.abs().sum(-1),dp.abs().sum(-1),cos.clamp(-1,1)])
    return torch.stack(fields,1).cpu().numpy()


def report(overall,groups):
    lines=['# 普通 OPD 的 DPC 诊断','',f"100 题，共 {overall['positions']:,} 个回答位置。温度 1.1，全词表。",'',
           '|c|触发位置|触发位置 ρ 均值|全局 ρ|整体缩放保留 L1|DPC 保留 L1|触发位置平均余弦|',
           '|---:|---:|---:|---:|---:|---:|---:|']
    for cap in CAPS:
        key=str(cap)
        row=overall[key]
        rho=row['rho_trigger']
        cos=row['cosine_trigger']
        rho_text=f"{rho['mean']:.3f}" if rho else 'NA'
        cos_text=f"{cos['mean']:.4f}" if cos else 'NA'
        lines.append(f"|{cap}|{row['trigger_fraction']:.1%}|{rho_text}|{row['rho_global']:.3f}|"
                     f"{row['scale_retained']:.1%}|{row['dpc_retained']:.1%}|{cos_text}|")
    lines.extend(['',f"绝对梯度最大的两个词元占 L1 的中位数为 {overall['c2']['median']:.1%}。"
                  f"占比超过 90% 的位置有 {overall['c2_above']['0.9']:.1%}。",''])
    for cap in CAPS:
        key=str(cap)
        lines.append(f"在 c={cap} 时，从最低到最高熵十分位，组内全局预算比依次为 "
                     + '、'.join(f"{g[key]['rho_global']:.3f}" for g in groups)+'。')
    lines.append('')
    if any(overall[str(c)]['rho_trigger'] and overall[str(c)]['rho_trigger']['mean']>=1.3 for c in CAPS):
        lines.append('至少一档触发位置的平均预算比达到探索性参考值 1.3。进入训练前，应结合上表的全局保留差异和余弦判断其实际价值。')
    else:
        lines.append('三档均未达到触发位置平均预算比 1.3 的参考值。暂缓进入训练，具体保留量与方向差异见上表。')
    lines.extend(['','|c|触发位置占原始 L1|触发位置中 ρ > 1.3|触发位置 C2 与 ρ 的 Spearman 相关|',
                  '|---:|---:|---:|---:|'])
    for cap in CAPS:
        row=overall[str(cap)]
        if row['rho_trigger'] and row['c2_rho_trigger_spearman'] is not None:
            lines.append(f"|{cap}|{row['trigger_raw_l1_share']:.1%}|{row['rho_above']['1.3']:.1%}|"
                         f"{row['c2_rho_trigger_spearman']:.3f}|")
    lines.append('')
    lines.append('本诊断只测量固定回答前缀上的梯度分配。准确率收益仍待验证。')
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')


@torch.inference_mode()
def main():
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from test_gradient import checks
    checks()
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher',type=Path,default=Path('/mnt/data3/ForkAudit/models/Qwen3-8B'))
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--prepare-only', action='store_true', help='Verify inputs and write config, without running a model')
    args = parser.parse_args()
    dirs=[args.root/'models/Qwen3-1.7B',args.teacher]
    tok=[AutoTokenizer.from_pretrained(d) for d in dirs]
    assert tok[0].get_vocab()==tok[1].get_vocab() and tok[0].all_special_ids==tok[1].all_special_ids
    revisions=json.loads((args.teacher/'download-verified.json').read_text())
    assert all(sha(args.teacher/k)==v for k,v in revisions.items())
    data={}
    archives={}
    expected=json.loads((HERE.parent/'internalization/inputs.json').read_text())
    for lane in range(4):
        f=args.root/f'run/P-projector/rollouts-{lane}.pt'
        archives[f.name]=sha(f)
        assert archives[f.name]==expected['archives'][f.name]
        for idx,prompt,_,answer in torch.load(f,weights_only=True):
            assert idx not in data and len(prompt)>0 and 0<len(answer)<=1024
            data[idx]=(prompt,answer)
    assert len(data)==1500
    ids=random.Random(SEED).sample(sorted(data),100)
    config=dict(student='Qwen/Qwen3-1.7B',teacher='Qwen/Qwen3-8B',teacher_sha256=revisions,
                student_sha256={p.name:sha(p) for p in dirs[0].glob('*.safetensors')},
                archives=archives,seed=SEED,ids=ids,temperature=1.1,caps=CAPS,
                pooling='all response positions, including emitted EOS; entropy rank ties in stable archive sample order',
                fp32_tolerance=TOL,forward='BF16 eval, no LoRA; per-position statistics FP32; summaries over stored scalars FP64',
                prompt='Archived student_prompts from pmath/data.py, nonthinking, no solution; identical token IDs on both sides',
                rollout=dict(top_k=20,top_p=.95,temperature=1.1,max_tokens=1024),chunk=32,
                tokenizer_vocab_entries=len(tok[0].get_vocab()), tokenizer_ids_equal=True)
    vocab_sizes=[AutoConfig.from_pretrained(d).vocab_size for d in dirs]
    assert vocab_sizes[0]==vocab_sizes[1] and max(tok[0].get_vocab().values())<vocab_sizes[0]
    config['logit_vocab_size']=vocab_sizes[0]
    config['answer_positions']=sum(len(data[idx][1]) for idx in ids)
    save(HERE/'config.json',config)
    if args.prepare_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required for frozen-model measurement')
    models=[AutoModelForCausalLM.from_pretrained(d,torch_dtype=torch.bfloat16,attn_implementation='sdpa',
            device_map={'':'cuda:0'},local_files_only=True).eval() for d in dirs]
    all_rows=[]
    columns=['entropy','l1','max_abs','c2']+[f'{k}_{c}' for c in CAPS for k in ('scale_l1','dpc_l1','cosine')]
    with gzip.open(HERE/'per_position.jsonl.gz','wt',compresslevel=5) as f:
        for idx in ids:
            prompt,answer=data[idx]
            tokens=torch.tensor([prompt+answer],device='cuda')
            h=[m.model(tokens,use_cache=False).last_hidden_state[0,len(prompt)-1:-1] for m in models]
            chunks=[]
            for start in range(0,len(answer),32):
                logits=[m.lm_head(z[start:start+32]) for m,z in zip(models,h)]
                chunks.append(position_stats(*logits))
            rows=np.concatenate(chunks)
            assert len(rows)==len(answer) and np.isfinite(rows).all()
            all_rows.append(rows)
            for pos,row in enumerate(rows):
                record=dict(task=idx,position=pos,token=answer[pos],**dict(zip(columns,row.tolist())))
                if not record['l1']:
                    record['c2']=None
                    for c in CAPS:
                        record[f'cosine_{c}']=None
                f.write(json.dumps(record,separators=(',',':'))+'\n')
    x=np.concatenate(all_rows)
    mass=x[:,1].sum(dtype=np.float64)
    overall=summarize(x,mass)
    groups=[summarize(x[ix],mass) for ix in np.array_split(np.argsort(x[:,0],kind='stable'),10)]
    save(HERE/'results.json',dict(overall=overall,entropy_deciles=groups,per_position_sha256=sha(HERE/'per_position.jsonl.gz')))
    report(overall,groups)


if __name__=='__main__':
    main()

"""Score archived next-token states, never re-tokenizing the response."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from score import MODELS

DATA = HERE.parents[2] / 'exploratory_teacher_shift_recovery'
CACHE = Path('/dev/shm/opd-high-probability-reversals')
FILES = [DATA/'independent_rollouts/Self.json', DATA/'real_prefixes.json', DATA/'inputs.json']


def trajectories():
    first, second, inputs = [json.loads(p.read_text()) for p in FILES]
    names = [r['name'] for r in first]
    assert len(set(names)) == len(names) == 32 and set(names) == set(second)
    rows = []
    for q, r in enumerate(first):
        name, p, a = r['name'], r['prompt_ids'], r['ids']
        assert p == inputs['prompts'][name]['ids']
        rows.append((name, q, 0, p, a, 0))
    for name, q, _, p, a, _ in rows.copy():
        b = second[name]['ids']
        common = next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b)))
        rows.append((name,q,1,p,b,min(common+1,len(a),len(b))))
    return rows


@torch.inference_mode()
def run(arm):
    torch.set_float32_matmul_precision('highest')
    CACHE.mkdir(exist_ok=True)
    support = arm == 'support'
    ids = None if support else np.load(CACHE/'support.npz')['ids']
    model = AutoModelForCausalLM.from_pretrained(MODELS['Base' if support else arm],
                dtype=torch.bfloat16 if support else torch.float32, attn_implementation='sdpa').eval().cuda()
    outputs, normalizers, meta = [], [], []
    offset = 0
    for ix, (name,q,source,p,a,cut) in enumerate(trajectories()):
        if cut == len(a):
            continue
        x = torch.tensor([p+a[:-1]], device='cuda')
        hidden = model.model(x, use_cache=False).last_hidden_state[0,len(p)-1+cut:]
        assert len(hidden)==len(a)-cut
        for j in range(0,len(hidden),128):
            z = model.lm_head(hidden[j:j+128]).float()
            if ix==0 and j==0:
                reference = model(x[:,:len(p)],use_cache=False,logits_to_keep=1).logits[0,-1].float()
                threshold = .55 if support else .002
                error = (reference-z[0]).abs().max().item()
                assert error < threshold, (arm,error)
                print('alignment max logit error',error,flush=True)
            if support:
                outputs.append(z.topk(16).indices.cpu().numpy().astype(np.int32))
            else:
                take = torch.tensor(ids[offset:offset+len(z)], device='cuda').long()
                outputs.append(z.gather(1,take).cpu().numpy())
                normalizers.append(z.logsumexp(1).cpu().numpy())
            offset += len(z)
        meta.extend((q,source,j,a[j]) for j in range(cut,len(a)))
        if (ix+1)%8==0:
            print(arm,ix+1,offset,flush=True)
    payload = {'ids':np.vstack(outputs),'meta':np.array(meta,dtype=np.int32)} if support else {
        'fp32':np.vstack(outputs),'logZ':np.concatenate(normalizers)}
    assert all(np.isfinite(v).all() for v in payload.values())
    if not support:
        assert offset==len(ids)
    tmp = CACHE/f'{arm}.partial.npz'
    np.savez(tmp,**payload)
    tmp.replace(CACHE/f'{arm}.npz')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=['support','Base','Teacher','A','F','M'])
    run(parser.parse_args().arm)

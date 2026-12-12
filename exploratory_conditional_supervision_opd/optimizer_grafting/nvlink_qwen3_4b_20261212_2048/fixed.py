import json
import sys
from itertools import repeat
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA = Path('/root/data/forkaudit/src/Rethinking-OPD/datasets/dapo-math-17k.parquet')
MODELS = Path('/root/data/forkaudit/assets/models')
def cached_model(name):
    candidate = Path('/dev/shm/forkaudit-scale') / name
    return candidate if (candidate / 'config.json').is_file() else MODELS / name

BASE = Path('/dev/shm/forkaudit-scale/Qwen3-4B')
TEACHER = cached_model('Qwen3-4B-Non-Thinking-RL-Math-Step500')

def model(path):
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation='sdpa',
                                               local_files_only=True).to('cuda').eval()

def logprobs(net, row):
    seq = torch.tensor([row['prompt'] + row['answer']],device='cuda')
    hidden = net.model(seq,use_cache=False).last_hidden_state[0,len(row['prompt'])-1:-1]
    for chunk in hidden.split(128):
        yield net.lm_head(chunk).log_softmax(-1)

@torch.inference_mode()
def score(label, path4, output):
    eval10 = ROOT
    # TensorFloat-32 speeds up the float32 matmuls while weights remain in their checkpoint precision.
    torch.set_float32_matmul_precision('high')
    panel = json.loads((eval10/'panel.json').read_text())
    assert len(panel)==32 and sum(len(r['answer']) for r in panel)==44686
    student=model(BASE)
    import hashlib
    fingerprint=hashlib.sha256((ROOT/'panel.json').read_bytes()+(ROOT/'weights.sha256').read_bytes()).hexdigest()
    cache=ROOT/f'fixed-{fingerprint}.pt'
    if cache.is_file():
        frozen=torch.load(cache,weights_only=True,map_location='cpu')
    else:
        teacher=model(TEACHER)
        frozen = []
        for row in panel:
            chunks = []
            for lp,t in zip(logprobs(student,row),logprobs(teacher,row),strict=True):
                p, indices = lp.topk(16)
                advantage = p.double().softmax(-1)*(t.gather(-1,indices).double()-p.double())
                chunks.append((p.cpu(),indices.cpu(),advantage.cpu()))
            frozen.append(chunks)
        del teacher
        temp=cache.with_suffix('.tmp')
        torch.save(frozen,temp)
        temp.replace(cache)
    assert len(frozen)==len(panel)
    result = {}
    checkpoints = [(label,path4)]
    for arm, path in checkpoints:
        net = student if arm == "base" else model(path)
        per_question = []
        for row, chunks in zip(panel,frozen,strict=True):
            loss, nll, entropy, kl_to_base, pos = 0., 0., 0., 0., 0
            scores = logprobs(net, row)
            baseline_scores = repeat(None, len(chunks)) if arm == 'base' else logprobs(student, row)
            for lp, lp_base, (p, indices, a) in zip(scores, baseline_scores, chunks, strict=True):
                ratio = (lp.gather(-1,indices.cuda()).cpu().double()-p.double()).clamp(-20,20).exp()
                objective = torch.minimum(a*ratio,a*ratio.clamp(.8,1.2))
                objective = torch.where(a<0,torch.maximum(3*a,objective),objective)
                loss -= objective.sum().item()
                n = lp.shape[0]
                target = torch.tensor(row['answer'][pos:pos+n],device='cuda')
                nll -= lp.gather(-1,target[:,None]).double().sum().item()
                probabilities = lp.exp()
                entropy -= (probabilities * lp).sum(dim=-1).double().sum().item()
                if lp_base is not None:
                    kl_to_base += (probabilities * (lp - lp_base)).sum(dim=-1).double().sum().item()
                pos += n
            assert pos == len(row['answer'])
            per_question.append(dict(qid=row['qid'],tokens=pos,loss_sum=loss,nll_sum=nll,entropy_sum=entropy,kl_to_base_sum=kl_to_base))
        result[arm] = per_question
        print('scored',arm,flush=True)
        del net

    temporary = output.with_suffix('.partial')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    temporary.replace(output)



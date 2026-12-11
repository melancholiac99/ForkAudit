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
    candidate = Path('/root/localstorage/forkaudit/direction-models') / name
    return candidate if (candidate / '.complete').is_file() else MODELS / name

BASE = cached_model('Qwen3-1.7B-boot')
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
def score(root):
    eval10 = root / "eval-step10"
    # TensorFloat-32 speeds up the float32 matmuls while weights remain in their checkpoint precision.
    torch.set_float32_matmul_precision('high')
    panel = json.loads((eval10/'panel.json').read_text())
    student, teacher = model(BASE), model(TEACHER)
    frozen = []
    for row in panel:
        chunks = []
        for lp,t in zip(logprobs(student,row),logprobs(teacher,row),strict=True):
            p, indices = lp.topk(16)
            advantage = p.double().softmax(-1)*(t.gather(-1,indices).double()-p.double())
            chunks.append((p.cpu(),indices.cpu(),advantage.cpu()))
        frozen.append(chunks)
    del teacher
    result = {}
    checkpoints = [('base', BASE)] + [
        (f'momentum_{step}', root / f'eval-step{step}' / 'momentum-fp32')
        for step in (10, 25, 50)
    ]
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
    output = ROOT / 'fixed-metrics.json'
    temporary = output.with_suffix('.partial')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    temporary.replace(output)


if __name__ == '__main__':
    score(Path(sys.argv[1]).resolve())

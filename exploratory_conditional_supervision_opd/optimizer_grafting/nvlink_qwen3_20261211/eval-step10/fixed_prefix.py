import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA = Path('/root/data/forkaudit/src/Rethinking-OPD/datasets/dapo-math-17k.parquet')
MODELS = Path('/root/data/forkaudit/assets/models')
BASE = MODELS/'Qwen3-1.7B-pinned'
TEACHER = MODELS/'Qwen3-4B-Non-Thinking-RL-Math-Step500'

def save(name, value):
    path = ROOT/name
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2)+'\n')
    tmp.replace(path)

def make_panel():
    import pyarrow.parquet as pq
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    rows = pq.read_table(DATA, columns=['prompt','extra_info']).to_pylist()
    def key(row):
        return re.sub(r'\s+', '', row['prompt'][0]['content']).casefold()
    consumed = {key(row) for row in rows[:4096]}
    ids_before = {row['extra_info']['index'] for row in rows[:4096]}
    selected = []
    for index, row in enumerate(rows[4096:], start=4096):
        qid = row['extra_info']['index']
        if qid in ids_before or key(row) in consumed:
            continue
        tokens = tokenizer.apply_chat_template(row['prompt'], add_generation_prompt=True,
                                               tokenize=True, enable_thinking=False)
        if len(tokens) > 1024:
            continue
        selected.append(dict(qid=qid, source_row=index, prompt=tokens))
        consumed.add(key(row))
        ids_before.add(qid)
        if len(selected) == 32:
            break
    assert len(selected) == 32
    engine = LLM(model=str(BASE), dtype='bfloat16', max_model_len=3072,
                 seed=42, gpu_memory_utilization=.65)
    for row, response in zip(selected, engine.generate(
            [{'prompt_token_ids':r['prompt']} for r in selected],
            [SamplingParams(n=1, temperature=1., top_p=1., top_k=-1, seed=42000+i, max_tokens=2048)
             for i in range(32)]), strict=True):
        assert row['prompt'] == list(response.prompt_token_ids)
        row['answer'] = list(response.outputs[0].token_ids)
        assert row['answer']
    save('panel.json', selected)

def model(path):
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation='sdpa',
                                               local_files_only=True).to('cuda').eval()

def logprobs(net, row):
    seq = torch.tensor([row['prompt'] + row['answer']],device='cuda')
    hidden = net.model(seq,use_cache=False).last_hidden_state[0,len(row['prompt'])-1:-1]
    for chunk in hidden.split(128):
        yield net.lm_head(chunk).log_softmax(-1)

@torch.inference_mode()
def score():
    # TensorFloat-32 speeds up the float32 matmuls while weights remain in their checkpoint precision.
    torch.set_float32_matmul_precision('high')
    panel = json.loads((ROOT/'panel.json').read_text())
    student, teacher = model(BASE), model(TEACHER)
    frozen = []
    for row in panel:
        chunks = []
        for lp,t in zip(logprobs(student,row),logprobs(teacher,row),strict=True):
            p, indices = lp.topk(16)
            advantage = p.double().softmax(-1)*(t.gather(-1,indices).double()-p.double())
            chunks.append((p.cpu(),indices.cpu(),advantage.cpu()))
        frozen.append(chunks)
    del student, teacher
    result = {}
    for arm, path in [('base',BASE),('adam',ROOT/'adam-fp32'),('graft',ROOT/'graft-fp32')]:
        net = model(path)
        per_question = []
        for row, chunks in zip(panel,frozen,strict=True):
            loss, nll, pos = 0., 0., 0
            for lp,(p,indices,a) in zip(logprobs(net,row),chunks,strict=True):
                ratio = (lp.gather(-1,indices.cuda()).cpu().double()-p.double()).clamp(-20,20).exp()
                objective = torch.minimum(a*ratio,a*ratio.clamp(.8,1.2))
                objective = torch.where(a<0,torch.maximum(3*a,objective),objective)
                loss -= objective.sum().item()
                n = lp.shape[0]
                target = torch.tensor(row['answer'][pos:pos+n],device='cuda')
                nll -= lp.gather(-1,target[:,None]).double().sum().item()
                pos += n
            assert pos == len(row['answer'])
            per_question.append(dict(qid=row['qid'],tokens=pos,loss_sum=loss,nll_sum=nll))
        result[arm] = per_question
        print('scored',arm,flush=True)
        del net
    n = np.array([row['tokens'] for row in result['base']])
    draws = np.random.default_rng(42).integers(len(n),size=(10000,len(n)))
    summary = {}
    for metric in ('loss_sum','nll_sum'):
        sums = {arm:np.array([row[metric] for row in values]) for arm,values in result.items()}
        delta = sums['graft']-sums['adam']
        ci = np.percentile(delta[draws].sum(axis=1)/n[draws].sum(axis=1),[2.5,97.5])
        summary[metric] = dict(mean={arm:float(v.sum()/n.sum()) for arm,v in sums.items()},
                               graft_minus_adam=float(delta.sum()/n.sum()), ci95=ci.tolist())
    save('fixed-prefix-results.json',dict(tokens=int(n.sum()),questions=len(n),summary=summary,per_question=result))

if __name__ == '__main__':
    if sys.argv[1] == 'panel':
        make_panel()
    else:
        score()

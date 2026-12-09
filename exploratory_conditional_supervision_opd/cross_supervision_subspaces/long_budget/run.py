"""Paired long-budget task evaluation on previously unused pilot question IDs."""
import argparse
import fcntl
import gzip
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, StoppingCriteria

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import BASE, CACHE, INSTRUCTION, Weights, assign, graders, load_model, questions
from benchmark import answers_at_budgets
from geometry import cross, spectrum

OUT = CACHE / 'long_budget'
ARMS = ['nativeA', 'oracle', 'G_matched']
BUDGETS = [4096, 16384, 32768]


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False) + '\n')
    tmp.replace(path)


@torch.inference_mode()
def configure(model, arm, records):
    weights = Weights(['B', 'A', 'G'] if arm == 'G_matched' else ['B', 'A'])
    if arm != 'G_matched':
        norm = assign(model, weights, arm)
    else:
        fingerprint = hashlib.sha256((HERE.parent/'inputs.sha256').read_bytes()).hexdigest()
        factors = OUT / ('G16_' + fingerprint)
        factors.mkdir(exist_ok=True)
        total = 0.
        for name, param in model.named_parameters():
            base = weights.get('B', name).float()
            if param.ndim != 2:
                param.copy_(base)
                continue
            path = factors / (name + '.pt')
            if path.exists():
                left, core, right = torch.load(path, map_location='cuda', weights_only=True)
            else:
                axes, _ = spectrum(weights.get('G', name) - base)
                core = cross(axes, weights.get('A', name) - base, 16)
                left, right = axes[0][:, :16], axes[1][:, :16]
                # Save the unscaled factors before per-matrix norm matching.
                tmp = path.with_suffix(f'.{os.getpid()}.tmp')
                torch.save([x.cpu() for x in (left, core, right)], tmp)
                tmp.replace(path)
            info = records[name]['transfer']['A_16']
            assert math.isclose(core.square().sum().item(), info['G'], rel_tol=1e-4)
            core *= math.sqrt(info['oracle'] / info['G'])
            base = base.cuda()
            param.copy_(base + (left @ core) @ right.T)
            total += sum(float(x.double().square().sum()) for x in (param-base).flatten().split(1<<20))
        norm = math.sqrt(total)
    source = 'g_control.json' if arm == 'G_matched' else 'panel.json'
    expected = json.loads((HERE.parent / source).read_text())[arm]['norm']
    assert math.isclose(norm, expected, rel_tol=2e-5), (arm, norm, expected)
    print('verified weights', arm, norm, flush=True)


class Progress(StoppingCriteria):
    def __init__(self, width, arm, qid):
        self.width, self.arm, self.qid = width, arm, qid

    def __call__(self, input_ids, scores, **kwargs):
        n = input_ids.shape[1] - self.width
        if n == 1 or n % 1024 == 0:
            print(self.arm, self.qid, 'generated', n, flush=True)
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--half", choices=["first", "second"], required=True)
    parser.add_argument("--cap16", action="store_true")
    args = parser.parse_args()
    half = args.half
    dest = OUT / "cap16" if args.cap16 else OUT
    dest.mkdir(exist_ok=True)
    budgets = BUDGETS[:2] if args.cap16 else BUDGETS
    OUT.mkdir(exist_ok=True)
    lock = (dest / ('run.lock' if half == 'first' else 'second.lock')).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_float32_matmul_precision('highest')
    old = {r['id'] for r in json.loads((HERE.parent/'task.json').read_text())['base']['rows']}
    assert len(old) == 32
    ids = np.random.default_rng(20261212).choice(sorted(set(range(500))-old), 64, replace=False).tolist()
    qs = questions('math500')
    manifest = dict(ids=ids, seed=20261212, arms=ARMS, budgets=BUDGETS,
                    questions_sha256=hashlib.sha256(json.dumps(qs,sort_keys=True).encode()).hexdigest())
    manifest_path = HERE / 'manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest
    else:
        save(manifest_path, manifest)
    extract, grade = graders()
    tok = AutoTokenizer.from_pretrained(BASE)
    model = load_model('Base')
    with gzip.open(HERE.parent/'matrix_results.jsonl.gz','rt') as f:
        records = {r['name']:r for r in map(json.loads,f)}
    batch_sizes = {}
    blocks = range(4) if half == "first" else range(4, 8)
    if args.cap16:
        work = [("oracle" if half == "first" else "G_matched", ids),
                ("nativeA", [i for i in ids if ids.index(i)//8 in blocks])]
    else:
        work = [(ARMS[(block+j)%3],ids[block*8:block*8+8]) for block in blocks for j in range(3)]
    for arm,subset in work:
        pending = [(i,dest/f'{arm}-{i}.json') for i in subset]
        pending = [(i,p) for i,p in pending if not p.exists()]
        if not pending:
            continue
        configure(model,arm,records)
        torch.cuda.empty_cache()
        from batch_decode import decode_batch, verified_batch_size
        if arm not in batch_sizes:
            batch_sizes[arm] = verified_batch_size(model,tok,arm,OUT)
        size = batch_sizes[arm]
        chunks = [pending[k:k+size] for k in range(0,len(pending),size)]
        while chunks:
            group = [(i,p) for i,p in chunks.pop(0) if not p.exists()]
            if not group:
                continue
            prompts = [tok.apply_chat_template([dict(role='user',content=qs[i]['problem']+'\n\n'+INSTRUCTION)],add_generation_prompt=True) for i,_ in group]
            print('decoding',arm,[i for i,_ in group],flush=True)
            def record(j,tokens):
                i,path = group[j]
                if path.exists():
                    return
                prompt = prompts[j]
                answers = answers_at_budgets(tok,tokens,budgets,extract)
                stops = model.generation_config.eos_token_id
                stopped = tokens[-1] in (stops if isinstance(stops,list) else [stops])
                assert stopped or len(tokens) == budgets[-1]
                save(path,dict(arm=arm,id=i,prompt=prompt,tokens=tokens,stopped=stopped,
                               decode_batch_size=len(group),answers=answers,
                               correct=[bool(a and grade(a,str(qs[i]['answer']))) for a in answers]))
                print('saved',path.name,len(tokens),flush=True)

            try:
                responses = list(decode_batch(model,tok,prompts,budgets[-1],record))
            except torch.OutOfMemoryError:
                if len(group) == 1:
                    raise
                responses = None
            if responses is None:
                torch.cuda.empty_cache()
                k = (len(group)+1)//2
                chunks[:0] = [group[:k],group[k:]]
                continue
            for j,tokens in enumerate(responses):
                record(j,tokens)


if __name__ == '__main__':
    main()

"""Reconstruct consumed DAPO rows and retrieve overlapping AIME statements."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import math
import re
import unicodedata

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer
import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/root/data/forkaudit/src/Rethinking-OPD/datasets')
TRAIN = BASE / 'dapo-math-17k.parquet'
TESTS = {2024: BASE / 'test_data/AIME24/test.parquet', 2025: ROOT / 'aime25.parquet'}
TOKENIZER = Path('/dev/shm/forkaudit-scale/Qwen3-4B')
TOKEN = re.compile(r'\d+(?:\.\d+)?|[^\W\d_]+|[^\s\w]', re.U)
WRAPPERS = (
    r'^Solve the following math problem step by step\..*?\n\s*\n',
    r'\s*Remember to put your answer on its own line after "Answer:"\.\s*$',
    r'\s*Please reason step by step, and put your final answer within \\boxed\{\}\.\s*$',
)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def problem(row):
    text = row['prompt'][0]['content']
    for wrapper in WRAPPERS:
        text = re.sub(wrapper, '', text, flags=re.S)
    return text.strip()

def normalize(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    return text.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac').replace('\\left', '').replace('\\right', '').replace('−', '-')

def lex(text):
    return TOKEN.findall(normalize(text).replace('$', '').replace('\\,', ''))

def terms(tokens, width):
    return set(zip(*(tokens[i:] for i in range(width))))

def features(tokens):
    compact = ''.join(tokens)
    words = [t for t in tokens if t.isalnum() and (len(t) > 2 or t.isnumeric())]
    masked = ['#' if t[:1].isdigit() else '@' if len(t) == 1 and t.isalpha() else t for t in tokens]
    return [
        set(compact[i:i+5] for i in range(len(compact) - 4)),
        set(words),
        terms(masked, 4),
    ]

def checkpoint_counts():
    configs = {}
    counts = {}
    for arm in ('adam', 'momentum', 'graft'):
        config = yaml.safe_load((ROOT / f'{arm}-formal/resolved.yaml').read_text())
        configs[arm] = config['data']
        assert config['trainer']['test_freq'] == -1 and not config['trainer']['val_before_train']
        counts[arm] = {}
        for step in (10, 25):
            snapshot = torch.load(ROOT / f'{arm}-formal/checkpoints/global_step_{step}/data.pt', weights_only=False, map_location='cpu')
            count = snapshot['_snapshot']['_main_snapshot']['_sampler_iter_state']['samples_yielded']
            assert count == step * 64 and snapshot['_steps_since_snapshot'] == 0
            counts[arm][step] = count
    data = configs['adam']
    assert all(other == data for other in configs.values())
    assert not data['shuffle'] and data['filter_overlong_prompts'] and data['train_max_samples'] == -1
    assert data['sampler']['class_name'] is None and data['train_files'] == str(TRAIN)
    return data, counts

def main():
    train = pq.read_table(TRAIN).to_pylist()
    data, counts = checkpoint_counts()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    valid = []
    for idx, row in enumerate(train):
        ids = tokenizer.apply_chat_template(row['prompt'], add_generation_prompt=True, tokenize=True, **data['apply_chat_template_kwargs'])
        if len(ids) <= data['max_prompt_length']:
            valid.append(idx)
    assert len(valid) == 17908
    steps = {idx: 1 + ix // 64 for ix, idx in enumerate(valid[:1600])}
    train_text = [problem(row) for row in train]
    train_tokens = [lex(text) for text in train_text]
    tf = [features(tokens) for tokens in train_tokens]
    inverted = [defaultdict(list) for _ in range(3)]
    for i, row in enumerate(tf):
        for metric, vals in enumerate(row):
            for val in vals:
                inverted[metric][val].append(i)
    ids = defaultdict(list)
    for i, tokens in enumerate(train_tokens):
        ids[tuple(tokens)].append(i)
    findings = []
    for year, path in TESTS.items():
        tests = pq.read_table(path).to_pylist()
        assert len(tests) == 30
        for q, test in enumerate(tests, 1):
            text = problem(test)
            tokens = lex(text)
            target = features(tokens)
            gold = str(test['reward_model']['ground_truth']).strip()
            scores = []
            for metric, vals in enumerate(target):
                matched = Counter()
                weights = {val: math.log((len(train) + 1) / (len(inverted[metric].get(val, [])) + 1)) + 1 for val in vals}
                for val in vals:
                    for i in inverted[metric].get(val, []):
                        matched[i] += weights[val]
                weight = sum(weights.values())
                scores.append({i: v / (weight + 0.28 * max(0, len(tf[i][metric]) - len(vals))) for i, v in matched.items()})
            candidate_ids = set(ids[tuple(tokens)])
            for score in scores:
                for rows in (score, {i:v for i,v in score.items() if i in steps},
                             {i:v for i,v in score.items() if str(train[i]['reward_model']['ground_truth']).strip() == gold}):
                    candidate_ids.update(sorted(rows, key=lambda x:(-rows[x],x))[:7])
            for metric, score in enumerate(scores):
                floor = (.56, .65, .50)[metric]
                candidate_ids.update(i for i, v in score.items() if v >= floor)
            candidates = []
            for i in sorted(candidate_ids, key=lambda x:-max(s.get(x, 0) for s in scores)):
                values = [round(s.get(i, 0), 4) for s in scores]
                candidates.append(dict(row=i, train_step=steps.get(i), id=train[i]['extra_info']['index'],
                                       scores=values, answer=train[i]['reward_model']['ground_truth'], text=train_text[i]))
            findings.append(dict(year=year, question=q, gold=gold, text=text,
                                 exact_rows=ids[tuple(tokens)], candidates=candidates))
    output = dict(sha256={str(p):digest(p) for p in [TRAIN,*TESTS.values()]},
                  tokenizer_sha256=digest(TOKENIZER / 'tokenizer.json'),
                  raw=len(train), usable=len(valid), counts=counts,
                  training_manifest=[dict(row=i,id=train[i]['extra_info']['index'],step=steps[i]) for i in valid[:1600]],
                  findings=findings)
    (ROOT / 'data-audit/matches.json').write_text(json.dumps(output, ensure_ascii=False, indent=2)+'\n')
    for f in findings:
        hits = [c for c in f['candidates'] if max(c['scores'][0],c['scores'][2])>=.5]
        print(f['year'],f['question'],'exact',f['exact_rows'],'high',[(c['row'],c['train_step'],c['scores']) for c in hits])
if __name__ == '__main__':
    main()

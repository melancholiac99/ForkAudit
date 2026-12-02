import collections
import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import evaluate as pilot
import importlib.util
spec = importlib.util.spec_from_file_location('cross_prefix_scoring', HERE.parent / 'analyze.py')
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)

SEEDS = (2002, 3003)


def select():
    rng = random.Random(20261124)
    tok = pilot.AutoTokenizer.from_pretrained(pilot.BASE, local_files_only=True)
    manifest, records = {}, []
    for source in pilot.SRC:
        directory = pilot.ROOT / 'run/evaluation' / source / 'aime24'
        archive = directory / '1001.json'
        receipt = pilot.read(directory / '1001.receipt.json')
        assert pilot.sha(archive) == receipt['sha256']
        data = pilot.read(archive)
        assert (data['seed'], data['enable_thinking'], data['max_new_tokens']) == (1001, True, pilot.LIMIT)
        folder = 'trajectory_audit/lambda_efficiency' if source == pilot.SRC[0] else 'ordinary_opd'
        metric = pilot.HERE.parent / folder / f'aime24_{source}.jsonl.gz'
        pool = collections.defaultdict(list)
        with gzip.open(metric, 'rt') as handle:
            for line in handle:
                row = json.loads(line)
                assert row['archive'] == receipt['sha256']
                hit = row['explicit']['first_right']
                if row['tokens'] > pilot.CUT and (hit is None or hit > pilot.CUT):
                    pool[row['hash']].append((row['q'], row['j']))
        for values in pool.values():
            values.sort()
            rng.shuffle(values)
        count = 0
        rejected = []
        while count < 100:
            keys = sorted(k for k, v in pool.items() if v)
            assert keys
            rng.shuffle(keys)
            for key in keys:
                while pool[key]:
                    q, j = pool[key].pop()
                    item = data['results'][q]
                    assert pilot.hashlib.sha256(item['problem'].encode()).hexdigest() == key
                    text = item['generations'][j]['full_generation']
                    enc = tok.backend_tokenizer.encode(text, add_special_tokens=False)
                    ids = enc.ids[:pilot.CUT]
                    prefix = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    if len(ids) != pilot.CUT or not text.startswith(prefix) or tok.encode(prefix, add_special_tokens=False) != ids:
                        rejected.append([q, j, 'round_trip'])
                        continue
                    events, _ = pilot.grader().events(prefix, [b for _, b in enc.offsets[:pilot.CUT]], item['ground_truth'])
                    if any(e[2] for e in events):
                        rejected.append([q, j, 'precut_hit'])
                        continue
                    msg=item['problem']+'\n\nPlease reason step by step, and put your final answer within \\boxed{}.'
                    prompt = tok.apply_chat_template([dict(role='user', content=msg)], tokenize=True, add_generation_prompt=True, enable_thinking=True)
                    assert len(prompt) + pilot.LIMIT <= 40960
                    records.append(dict(id=f'{source}-{q}-{j}', source=source, question=key, gold=item['ground_truth'], sample=j, question_index=q, prefix=prefix, prefix_ids=ids, prompt_ids=prompt, input_hash=pilot.tokenhash(prompt+ids)))
                    count += 1
                    break
                if count == 100:
                    break
        manifest[source] = dict(archive=receipt['sha256'], metrics=pilot.sha(metric), rejected=rejected)
    assert len({r['input_hash'] for r in records}) == 200
    pilot.put(HERE/'prefixes.json', dict(archives=manifest, records=records, tokenizer_sha256=pilot.sha(pilot.BASE/'tokenizer.json')))


def run(model, lane):
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest
    import evaluate_math as official
    arm, step = model.split('@')
    ck = pilot.ROOT / f'run/{arm}/checkpoint-{step}'
    digest = pilot.sha(ck/'adapter_model.safetensors')
    assert digest == pilot.read(pilot.ROOT/f'run/evaluation/{model}/aime24/1001.receipt.json')['adapter_sha256']
    records = pilot.read(HERE/'prefixes.json')['records'][lane::2]
    llm = None
    for start in range(0, len(records), 10):
        batch = records[start:start+10]
        for seed in SEEDS:
            dst = HERE/f'{model}-{lane}-{start:03d}-{seed}.jsonl.gz'
            if dst.exists():
                with gzip.open(dst, 'rt') as f:
                    done = [json.loads(line) for line in f]
                assert [r['input_hash'] for r in done] == [r['input_hash'] for r in batch]
                assert all(r['adapter_sha256'] == digest and r['seed'] == seed for r in done)
                continue
            if llm is None:
                llm, _ = official.load_vllm_model(str(pilot.BASE), str(ck), gpu_memory_utilization=.90, tensor_parallel_size=1,max_model_len=40960,enable_thinking=True)
                req = LoRARequest('checkpoint_lora', 1, str(ck))
                llm.llm_engine.add_lora(req)
                assert 1 in llm.llm_engine.list_loras()
            cfg = SamplingParams(n=1,seed=seed,temperature=1.,top_p=.95,top_k=-1,min_p=0.,presence_penalty=0.,max_tokens=pilot.LIMIT-pilot.CUT)
            outputs = llm.generate([dict(prompt_token_ids=r['prompt_ids']+r['prefix_ids']) for r in batch],cfg,lora_request=req)
            with gzip.open(dst.with_suffix('.pending'),'wt') as f:
                for r,o in zip(batch,outputs,strict=True):
                    assert pilot.tokenhash(o.prompt_token_ids)==r['input_hash']
                    s, = o.outputs
                    assert s.finish_reason in ('length','stop') and 0<len(s.token_ids)<=22528
                    print(json.dumps(dict(id=r['id'],model=model,seed=seed,input_hash=r['input_hash'],adapter_sha256=digest,suffix=s.text,ids=list(s.token_ids),finish=s.finish_reason)),file=f)
            dst.with_suffix('.pending').replace(dst)

if __name__=='__main__':
    if sys.argv[1]=='select':
        select()
    else:
        run(sys.argv[1], int(sys.argv[2]))

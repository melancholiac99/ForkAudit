import collections
import gzip
import json
import random
import sys
import time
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
    from vllm.sampling_params import RequestOutputKind
    import evaluate_math as official
    arm, step = model.split('@')
    ck = pilot.ROOT / f'run/{arm}/checkpoint-{step}'
    digest = pilot.sha(ck/'adapter_model.safetensors')
    assert digest == pilot.read(pilot.ROOT/f'run/evaluation/{model}/aime24/1001.receipt.json')['adapter_sha256']
    records = pilot.read(HERE/'prefixes.json')['records'][lane::2]
    cache = HERE / '.completed' / model / str(lane)
    cache.mkdir(parents=True, exist_ok=True)
    shards = {}
    pending = []
    active = {}
    for start in range(0, len(records), 10):
        batch = records[start:start+10]
        for seed in SEEDS:
            dst = HERE/f'{model}-{lane}-{start:03d}-{seed}.jsonl.gz'
            if dst.exists():
                with gzip.open(dst, 'rt') as f:
                    done = [json.loads(line) for line in f]
                assert [r['input_hash'] for r in done] == [r['input_hash'] for r in batch]
                assert all(r['adapter_sha256']==digest and r['seed']==seed for r in done)
                continue
            shards[start,seed] = dst
        # Adjacent seeds for one input can share its cached 16k prefill.
        for index, record in enumerate(batch, start):
            for seed in SEEDS:
                if (start,seed) not in shards:
                    continue
                path = cache / f'{index}-{seed}.json'
                if path.exists():
                    saved = pilot.read(path)
                    assert (saved['input_hash'],saved['seed'],saved['adapter_sha256']) == (record['input_hash'],seed,digest)
                else:
                    pending.append((index,seed))

    def pack(start, seed):
        dst = shards.get((start,seed))
        if dst is None:
            return
        paths = [cache/f'{i}-{seed}.json' for i in range(start,min(start+10,len(records)))]
        if all(p.exists() for p in paths):
            with gzip.open(dst.with_suffix('.pending'),'wt') as f:
                for path in paths:
                    f.write(path.read_text())
            dst.with_suffix('.pending').replace(dst)
            del shards[start,seed]
            for path in paths:
                path.unlink()

    for start, seed in list(shards):
        pack(start,seed)
    if not pending:
        return
    from decode_speed import choose, executor
    backend = choose(model,lane) if model != 'R@100' else 'mp'
    with executor(official,backend):
        llm, _ = official.load_vllm_model(str(pilot.BASE),str(ck),gpu_memory_utilization=.90,
                                          tensor_parallel_size=1,max_model_len=40960,enable_thinking=True)
    engine = llm.llm_engine
    req = LoRARequest('checkpoint_lora',1,str(ck))
    engine.add_lora(req)
    assert 1 in engine.list_loras()
    configs = {seed:SamplingParams(n=1,seed=seed,temperature=1.,top_p=.95,top_k=-1,min_p=0.,
                                   presence_penalty=0.,max_tokens=pilot.LIMIT-pilot.CUT,
                                   output_kind=RequestOutputKind.FINAL_ONLY) for seed in SEEDS}
    # Count emitted IDs even for requests still in flight. FINAL_ONLY disk
    # output otherwise makes short timing windows depend on completion lengths.
    emitted = 0
    process_outputs = engine.output_processor.process_outputs
    def count_outputs(outputs, *args, **kwargs):
        nonlocal emitted
        emitted += sum(len(o.new_token_ids) for o in outputs)
        return process_outputs(outputs, *args, **kwargs)
    engine.output_processor.process_outputs = count_outputs

    widths = (14, 16, 16, 14) if lane == 0 else (16, 14, 14, 16)
    phase = 0
    width = widths[phase]
    rates = {14: [], 16: []}
    window_start = time.monotonic()
    sample_start = None
    cursor = completed = 0
    started = time.monotonic()
    while cursor < len(pending) or active:
        if phase < len(widths) and cursor < len(pending):
            now = time.monotonic()
            if sample_start is None and now - window_start >= 90 and len(active) <= width:
                sample_start = (now, emitted)
            if sample_start is not None and now - sample_start[0] >= 180:
                rate = (emitted - sample_start[1]) / (now - sample_start[0])
                rates[width].append(rate)
                print(f'width={width} measured_output_tokens_per_second={rate:.1f}', flush=True)
                phase += 1
                if phase == len(widths):
                    width = max(rates, key=lambda k: sum(rates[k]) / len(rates[k]))
                    print(f'selected width={width} measurements={rates}', flush=True)
                    if width == 16 and 18 not in rates:
                        # Only test a wider queue when the previous increase
                        # improved throughput. Compare concurrent workloads
                        # in reversed order on the two lanes.
                        widths += (16, 18, 18, 16) if lane == 0 else (18, 16, 16, 18)
                        rates = {16: [], 18: []}
                        width = widths[phase]
                else:
                    width = widths[phase]
                window_start = now
                sample_start = None
        while cursor < len(pending) and len(active) < width:
            index,seed = pending[cursor]
            record = records[index]
            key = f'{index}-{seed}'
            engine.add_request(key,dict(prompt_token_ids=record['prompt_ids']+record['prefix_ids']),configs[seed],lora_request=req)
            active[key] = index,seed
            cursor += 1
        for output in engine.step():
            if not output.finished:
                continue
            index,seed = active.pop(output.request_id)
            record = records[index]
            assert pilot.tokenhash(output.prompt_token_ids)==record['input_hash']
            sample, = output.outputs
            assert sample.finish_reason in ('stop','length') and 0<len(sample.token_ids)<=pilot.LIMIT-pilot.CUT
            pilot.put(cache/f'{index}-{seed}.json',dict(id=record['id'],model=model,seed=seed,
                      input_hash=record['input_hash'],adapter_sha256=digest,suffix=sample.text,
                      ids=list(sample.token_ids),finish=sample.finish_reason))
            completed += 1
            print(f'{model} lane={lane} saved={completed}/{len(pending)} elapsed={time.monotonic()-started:.1f}s',flush=True)
            pack(index//10*10,seed)
    assert not shards

if __name__=='__main__':
    if sys.argv[1]=='select':
        select()
    else:
        run(sys.argv[1], int(sys.argv[2]))

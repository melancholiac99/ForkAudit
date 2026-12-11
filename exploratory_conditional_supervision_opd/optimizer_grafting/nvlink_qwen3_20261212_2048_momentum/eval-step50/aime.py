import gzip
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

local_env = Path('/root/localstorage/forkaudit/env')
local_python = local_env / 'bin/python'
if (__name__ == '__main__' and (local_env / '.aime-runtime-verified').is_file()
        and local_python.is_file() and Path(sys.executable) != local_python):
    os.execv(local_python, [str(local_python), *sys.argv])

import pyarrow.parquet as pq
from transformers import AutoTokenizer
from grade_aime import correct
from vllm import LLM, SamplingParams

root = Path(__file__).resolve().parent
base = Path('/root/data/forkaudit/assets/models/Qwen3-1.7B-boot')
data24 = Path('/root/data/forkaudit/src/Rethinking-OPD/datasets/test_data/AIME24/test.parquet')
cap = 38912

def boxed(text):
    start = text.rfind(r'\boxed{')
    if start < 0:
        return ''
    start += len(r'\boxed{')
    depth = 1
    for i in range(start, len(text)):
        depth += (text[i] == '{') - (text[i] == '}')
        if not depth:
            return text[start:i].strip()
    return ''


def result_rows(job, result):
    year, index, ids, gold = job
    assert list(result.prompt_token_ids) == ids
    assert {item.index for item in result.outputs} == set(range(12))
    for item in result.outputs:
        answer = boxed(item.text)
        yield dict(year=year, question=index, sample=item.index, seed=1001+index,
                   gold=gold, correct=correct(answer, gold), answer=answer,
                   length=len(item.token_ids), stop=item.finish_reason, ids=list(item.token_ids))


def generate_and_journal(engine, jobs, prompts, params, final):
    if not jobs:
        return []
    by_prompt = {tuple(job[2]):job for job in jobs}
    if len(by_prompt) != len(jobs):
        # Preserve native ordering if two prompts are token-for-token identical.
        return engine.generate(prompts, params)
    original_step = engine.llm_engine.step
    recorded = set()

    def save_completed_questions():
        outputs = original_step()
        for output in outputs:
            if not output.finished:
                continue
            job = by_prompt[tuple(output.prompt_token_ids)]
            key = job[0], job[1]
            if key in recorded:
                continue
            stem = final.name.removesuffix('.gz')
            record = final.parent/f'{stem}.{os.getpid()}.{key[0]}-{key[1]}.partial'
            tmp = record.with_suffix('.writing')
            with tmp.open('wb') as raw:
                with gzip.open(raw, 'wt', compresslevel=1) as stream:
                    for row in result_rows(job, output):
                        stream.write(json.dumps(row)+'\n')
                raw.flush()
                os.fsync(raw.fileno())
            tmp.replace(record)
            recorded.add(key)
        return outputs

    with patch.object(engine.llm_engine, 'step', new=save_completed_questions):
        outputs = engine.generate(prompts, params)
    assert len(recorded) == len(jobs)
    return outputs


def main(arm, lane, start_only=None):
    dataset = {2024:pq.read_table(data24).to_pylist(), 2025:pq.read_table(root/'aime25.parquet').to_pylist()}
    assert all(len(rows) == 30 for rows in dataset.values())
    assert all(len({r['prompt'][0]['content'] for r in rows}) == 30 for rows in dataset.values())
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model_path = Path(os.environ.get('FORKAUDIT_EVAL_MODEL', str(root/arm)))
    assert tokenizer.get_vocab() == AutoTokenizer.from_pretrained(model_path, local_files_only=True).get_vocab()
    jobs = []
    for year, rows in dataset.items():
        for index, row in enumerate(rows):
            if index % 2 != lane:
                continue
            ids = tokenizer.apply_chat_template(row['prompt'], tokenize=True, add_generation_prompt=True, enable_thinking=False)
            jobs.append((year, index, ids, row['reward_model']['ground_truth']))
    engine = LLM(model=str(model_path), tokenizer=str(base), dtype='bfloat16',
                 max_model_len=cap+max(len(x[2]) for x in jobs), seed=1001,
                 tensor_parallel_size=1, enable_prefix_caching=True, gpu_memory_utilization=float(os.getenv("FORKAUDIT_EVAL_GPU_MEMORY", ".91")),
                 disable_log_stats=False)
    starts = range(0, len(jobs), 10) if start_only is None else (start_only,)
    for start in starts:
        group = jobs[start:start+10]
        final = root/f'{arm}-{lane}-{start:03}.jsonl.gz'
        if final.exists():
            with gzip.open(final,'rt') as f:
                assert sum(1 for _ in f) == 12*len(group)
            continue
        recovered = {}
        expected_gold = {(year, index): gold for year, index, _, gold in group}
        for partial in sorted(final.parent.glob(final.name.removesuffix('.gz') + '*.partial')):
            try:
                with gzip.open(partial,'rt') as f:
                    for line in f:
                        row = json.loads(line)
                        if not isinstance(row, dict):
                            continue
                        key = row.get('year'), row.get('question')
                        sample, ids = row.get('sample'), row.get('ids')
                        if any(type(value) is not int for value in (*key, sample)):
                            continue
                        if (key not in expected_gold or row.get('gold') != expected_gold[key]
                                or row.get('seed') != 1001+key[1] or sample not in range(12)
                                or not isinstance(ids, list) or len(ids) != row.get('length') or len(ids) > cap):
                            continue
                        recovered.setdefault(key,{})[sample] = row
            except (EOFError, OSError, UnicodeDecodeError, json.JSONDecodeError):
                # A terminated process may leave an incomplete gzip member.
                continue
        complete = {key:rows for key,rows in recovered.items() if set(rows)==set(range(12))}
        missing = [j for j in group if (j[0],j[1]) not in complete]
        prompts = [{'prompt_token_ids':j[2]} for j in missing]
        params = [SamplingParams(n=12, seed=1001+j[1], temperature=.7, top_p=.95, top_k=-1, max_tokens=cap) for j in missing]
        outputs = generate_and_journal(engine, missing, prompts, params, final)
        tmp = final.with_suffix(f'.{os.getpid()}.partial')
        with gzip.open(tmp,'wt',compresslevel=1) as f:
            for year,index,_,gold in group:
                for row in complete.get((year,index),{}).values():
                    assert row['gold']==gold
                    row['correct'] = correct(row['answer'],gold)
                    f.write(json.dumps(row)+'\n')
            for job, result in zip(missing, outputs, strict=True):
                for row in result_rows(job, result):
                    f.write(json.dumps(row)+'\n')
        if not final.exists():
            tmp.replace(final)
        print(arm,lane,'completed questions',start+len(group),flush=True)

if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv)>3 else None)

import gzip
import json
import os
import sys
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer
from grade_aime import correct
from vllm import LLM, SamplingParams

root = Path(__file__).resolve().parent
base = Path('/root/data/forkaudit/assets/models/Qwen3-1.7B-pinned')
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

def main(arm, lane, start_only=None):
    dataset = {2024:pq.read_table(data24).to_pylist(), 2025:pq.read_table(root/'aime25.parquet').to_pylist()}
    assert all(len(rows) == 30 for rows in dataset.values())
    assert all(len({r['prompt'][0]['content'] for r in rows}) == 30 for rows in dataset.values())
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    assert tokenizer.get_vocab() == AutoTokenizer.from_pretrained(root/arm, local_files_only=True).get_vocab()
    jobs = []
    for year, rows in dataset.items():
        for index, row in enumerate(rows):
            if index % 2 != lane:
                continue
            ids = tokenizer.apply_chat_template(row['prompt'], tokenize=True, add_generation_prompt=True, enable_thinking=False)
            jobs.append((year, index, ids, row['reward_model']['ground_truth']))
    engine = LLM(model=str(root/arm), tokenizer=str(base), dtype='bfloat16',
                 max_model_len=cap+max(len(x[2]) for x in jobs), seed=1001,
                 tensor_parallel_size=1, enable_prefix_caching=True, gpu_memory_utilization=.91)
    starts = range(0, len(jobs), 10) if start_only is None else (start_only,)
    for start in starts:
        group = jobs[start:start+10]
        final = root/f'{arm}-{lane}-{start:03}.jsonl.gz'
        if final.exists():
            with gzip.open(final,'rt') as f:
                assert sum(1 for _ in f) == 12*len(group)
            continue
        recovered = {}
        for partial in final.parent.glob(final.name.removesuffix('.gz') + '*.partial'):
            try:
                with gzip.open(partial,'rt') as f:
                    for line in f:
                        row = json.loads(line)
                        key = (row['year'],row['question'])
                        recovered.setdefault(key,{})[row['sample']] = row
            except (EOFError, OSError, json.JSONDecodeError):
                # A terminated process may leave an incomplete gzip member.
                continue
        complete = {key:rows for key,rows in recovered.items() if set(rows)==set(range(12))}
        missing = [j for j in group if (j[0],j[1]) not in complete]
        prompts = [{'prompt_token_ids':j[2]} for j in missing]
        params = [SamplingParams(n=12, seed=1001+j[1], temperature=.7, top_p=.95, top_k=-1, max_tokens=cap) for j in missing]
        outputs = engine.generate(prompts, params) if missing else []
        tmp = final.with_suffix(f'.{os.getpid()}.partial')
        with gzip.open(tmp,'wt',compresslevel=1) as f:
            for year,index,_,gold in group:
                for row in complete.get((year,index),{}).values():
                    assert row['gold']==gold
                    row['correct'] = correct(row['answer'],gold)
                    f.write(json.dumps(row)+'\n')
            for (year, index, ids, gold), result in zip(missing, outputs, strict=True):
                assert list(result.prompt_token_ids) == ids and len(result.outputs) == 12
                for item in result.outputs:
                    answer = boxed(item.text)
                    row = dict(year=year, question=index, sample=item.index, seed=1001+index,
                               gold=gold, correct=correct(answer, gold), answer=answer,
                               length=len(item.token_ids), stop=item.finish_reason, ids=list(item.token_ids))
                    f.write(json.dumps(row)+'\n')
        if not final.exists():
            tmp.replace(final)
        print(arm,lane,'completed questions',start+len(group),flush=True)

if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv)>3 else None)

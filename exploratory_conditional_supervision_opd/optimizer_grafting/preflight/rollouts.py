"""Freeze an on-policy complete-A batch and a balanced, seeded question split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer


def batch(model, data, count, max_prompt, seed, thinking):
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    seen = set()
    rows = []
    for part in pq.ParquetFile(data).iter_batches(columns=["prompt"]):
        for prompt in part.column(0).to_pylist():
            key = hashlib.sha256(json.dumps(prompt, sort_keys=True).encode()).hexdigest()
            if key in seen:
                continue
            ids = tokenizer.apply_chat_template(
                prompt, tokenize=True, add_generation_prompt=True, enable_thinking=thinking
            )
            if len(ids) > max_prompt:
                continue
            seen.add(key)
            rows.append(dict(question=key, prompt_ids=ids))
            if len(rows) == count:
                folds = np.zeros(count, dtype=int)
                folds[np.random.default_rng(seed).permutation(count)[count // 2 :]] = 1
                return [dict(row, fold=int(fold)) for row, fold in zip(rows, folds, strict=True)]
    raise ValueError(f"Need {count} eligible unique prompts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-prompt", type=int, default=1024)
    parser.add_argument("--max-response", type=int, default=2048)
    parser.add_argument("--thinking", action="store_true")
    args = parser.parse_args()
    if args.count < 2 or args.count % 2 or not 0 <= args.rank < args.world_size:
        parser.error("Use an even prompt count and a rank in the world")
    from vllm import LLM, SamplingParams

    rows = batch(args.student, args.data, args.count, args.max_prompt, args.seed, args.thinking)
    selected = list(enumerate(rows))[args.rank :: args.world_size]
    model = LLM(
        model=str(args.student), dtype="bfloat16", tensor_parallel_size=1,
        max_model_len=args.max_prompt + args.max_response, gpu_memory_utilization=0.5,
        enforce_eager=True, seed=args.seed,
    )
    decoded = model.generate(
        [{"prompt_token_ids": row["prompt_ids"]} for _, row in selected],
        [SamplingParams(temperature=1, top_p=1, top_k=-1, max_tokens=args.max_response,
                        seed=args.seed + i) for i, _ in selected],
        use_tqdm=False,
    )
    result = []
    for (i, row), output in zip(selected, decoded, strict=True):
        answer = output.outputs[0]
        if not answer.token_ids or list(output.prompt_token_ids) != row["prompt_ids"]:
            raise RuntimeError(f"Invalid rollout for {row['question']}")
        result.append(dict(row, index=i, seed=args.seed+i, response_ids=list(answer.token_ids),
                           finish=answer.finish_reason))
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output / f"rank-{args.rank}.json"
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(result) + "\n")
    tmp.replace(dest)


if __name__ == "__main__":
    main()

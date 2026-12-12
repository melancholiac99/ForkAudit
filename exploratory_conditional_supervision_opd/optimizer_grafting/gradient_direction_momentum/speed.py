"""Reconstruct evaluation wall time on the original host from logs and shard metadata."""

import gzip
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/data5/ForkAudit/r1-gradient-direction-momentum")


def summarize(shards, lengths):
    start = min(row["started"] for row in shards)
    end = max(row["last_write"] for row in shards)
    elapsed = end - start
    return dict(samples=len(lengths), tokens=sum(lengths), mean=np.mean(lengths),
                p95=np.percentile(lengths, 95), capped=lengths.count(38912),
                cap_rate=lengths.count(38912)/len(lengths), wall_s=elapsed,
                tokens_per_s=sum(lengths)/elapsed,
                load_gpu_s=sum(row["load_s"] for row in shards),
                profile_kv_warmup_gpu_s=sum(row["init_s"] for row in shards),
                generation_gpu_s=sum(row["generation_s"] for row in shards))


def evaluate_speed(step):
    shards, cards, all_lengths = [], {}, []
    for gpu in range(2):
        lengths = []
        logs = []
        for year in ("aime24", "aime25"):
            for lane in (gpu, gpu+2):
                log = ROOT / f"{step}-{year}-{lane}.log"
                raw = log.read_bytes()
                logs.append(log.name.encode() + b"\n" + raw + b"\n")
                text = raw.decode()
                assert text.count("Initializing a V1 LLM engine") == 1
                assert "disable_log_stats': True" in text
                assert "tensor_parallel_size=1" in text and "kv_cache_dtype=auto" in text
                start = subprocess.check_output(["stat", "-c", "%w", log], text=True).strip()
                started = datetime.fromisoformat(start).timestamp()
                path = ROOT / "evaluation" / str(step) / year / f"{lane}.jsonl.gz"
                receipt = path.with_suffix(".receipt.json")
                meta = json.loads(receipt.read_text())
                assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256"]
                with gzip.open(path, "rt") as stream:
                    rows = list(map(json.loads, stream))
                sizes = [len(row["ids"]) for row in rows]
                assert sizes == [row["length"] for row in rows]
                assert len(rows) == meta["rows"] == len(range(lane, 30, 4))*12
                assert started < path.stat().st_mtime <= receipt.stat().st_mtime
                lengths.extend(sizes)
                def number(pattern):
                    return float(re.search(pattern, text)[1].replace(",", ""))
                times = re.findall(r"Processed prompts:.*?(\d+)/(\d+) \[(\d+):(\d+)", text)
                done, total, minutes, seconds = map(int, times[-1])
                assert done == total == len(rows)
                shards.append(dict(gpu=gpu, year=year, lane=lane, started=started,
                    last_write=path.stat().st_mtime, receipt_time=receipt.stat().st_mtime,
                    log_sha256=hashlib.sha256(raw).hexdigest(), samples=total, tokens=sum(sizes),
                    load_s=number(r"Model loading took .*? GiB and ([\d.]+) seconds"),
                    init_s=number(r"warmup model\) took ([\d.]+) seconds"),
                    kv_tokens=int(number(r"GPU KV cache size: ([\d,]+) tokens")),
                    generation_s=minutes*60 + seconds,
                    preemption_mentions=text.lower().count("preempt")))
        (HERE / f"step{step}-gpu{gpu}.log.gz").write_bytes(gzip.compress(b"".join(logs), mtime=0))
        cards[gpu] = summarize(shards[-4:], lengths)
        all_lengths.extend(lengths)
    total = summarize(shards, all_lengths)
    result = dict(step=step, overall=total, cards=cards, shards=shards)
    if step == 10:
        start = datetime.fromisoformat("2026-12-12T15:57:04.358685+08:00").timestamp()
        total["service_to_output_s"] = max(s["last_write"] for s in shards) - start
        total["service_to_output_tokens_per_s"] = total["tokens"]/total["service_to_output_s"]
    (HERE / f"speed-{step}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(total, cards)


if __name__ == "__main__":
    evaluate_speed(int(sys.argv[1]))

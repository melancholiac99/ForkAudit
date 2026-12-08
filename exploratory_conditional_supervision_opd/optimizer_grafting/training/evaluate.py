import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from train import ROOT, HERE

sys.path.insert(0, str(HERE.parents[1]))
import run_sequence as hist


def lane(gpu):
    for task in hist.TASKS:
        for attempt in range(3):
            if hist.verified(ROOT, "GraftA", task, gpu):
                break
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(gpu),
                TMPDIR=str(ROOT / "formal/tmp"),
                XDG_CACHE_HOME=str(ROOT / "formal/cache"),
                HF_HUB_OFFLINE="1",
                OPENBLAS_NUM_THREADS="1",
            )
            with (ROOT / f"eval-{task}-{gpu}.log").open("a") as log:
                p = subprocess.Popen(
                    [hist.EP, __file__, task, str(gpu)],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                while p.poll() is None:
                    try:
                        p.wait(timeout=25)
                    except subprocess.TimeoutExpired:
                        if hist.verified(ROOT, "GraftA", task, gpu):
                            p.terminate()
        assert hist.verified(ROOT, "GraftA", task, gpu), (task, gpu)


def summarize():
    out = {}
    paired = {}
    per = {}
    rng = np.random.default_rng(42)
    for task in hist.TASKS:
        n, k = (500, 2) if task == "math500" else (30, 12)
        draws = rng.integers(n, size=(10000, n))
        out[task] = {}
        per[task] = {}
        estimates = {}
        for arm, base, label in [
            ("Base", hist.SHORT, "B0"),
            ("A", hist.SHORT, "short50"),
            ("GraftA", ROOT, "GraftA"),
        ]:
            v = np.full((n, k, 3), np.nan)
            for i in range(4):
                assert hist.verified(base, label, task, i)
                with gzip.open(
                    base / "evaluation" / label / task / f"{i}.jsonl.gz", "rt"
                ) as f:
                    for line in f:
                        r = json.loads(line)
                        q, j = r["question"], r["sample"]
                        assert q % 4 == i and np.isnan(v[q, j, 0])
                        v[q, j] = [r["correct"], r["length"], not r["answer"]]
            assert np.isfinite(v).all()
            out[task][arm] = dict(
                zip(("accuracy", "length", "missing"), v.mean(axis=(0, 1)).tolist())
            )
            h = v[:, :, 0].mean(1)
            estimates[arm] = np.r_[h.mean(), h[draws].mean(1)]
            per[task][arm] = v.mean(1).tolist()
        paired[task] = {a: estimates["GraftA"] - estimates[a] for a in ("A", "Base")}
    paired["aime_macro"] = {
        a: (paired["aime24"][a] + paired["aime25"][a]) / 2 for a in ("A", "Base")
    }
    out["aime_macro"] = {
        a: (out["aime24"][a]["accuracy"] + out["aime25"][a]["accuracy"]) / 2
        for a in ("GraftA", "A", "Base")
    }
    out["paired_pp"] = {
        task: {
            a: [v[0] * 100, *np.quantile(v[1:] * 100, [0.025, 0.975]).tolist()]
            for a, v in m.items()
        }
        for task, m in paired.items()
    }
    (HERE / "per_question.json").write_text(json.dumps(per) + "\n")
    (HERE / "evaluation.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.path.insert(0, str(HERE.parents[2] / "exploratory_selfrl_opd"))
        import benchmark

        benchmark.ROOT = ROOT
        benchmark.model_path = lambda _: ROOT / "export"
        benchmark.shard("GraftA", sys.argv[1], int(sys.argv[2]))
    else:
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lane, range(4)))
        summarize()

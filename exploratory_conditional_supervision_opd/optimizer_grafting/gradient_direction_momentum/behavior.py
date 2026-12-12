"""Exploratory paired behavior checks on raw AIME shards. No model calls."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from compare_steps import GEOMETRY, HERE, load_counts

ROOT = Path("/mnt/data5/ForkAudit")
BUDGETS = [4096, 8192, 16384, 24576, 32768, 38912]
YEARS = ["aime24", "aime25"]
SEED = 20261212
FIVE = [1, 8, 19, 22, 24]


def extract(step):
    roots = {
        "lightweight": ROOT / "r1-gradient-direction-momentum",
        "momentum": Path.home() / ".local/share/ForkAudit/momentum-formal50",
        "graft": ROOT / "first-generation-aime" / str(step),
    }
    panel = json.loads((HERE.parent / "training/intermediate_aime/per_question.json").read_text())
    expected = load_counts("step10" if step == 10 else "primary", step)
    counts = {}
    hashes = {}
    audit = []
    grader = None
    for name, folder in roots.items():
        for year_index, year in enumerate(YEARS):
            for lane in range(4):
                path = folder / "evaluation" / str(step) / year / f"{lane}.jsonl.gz"
                receipt = json.loads(path.with_suffix(".receipt.json").read_text())
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                assert digest == receipt["sha256"]
                hashes[f"{name}/{year}/{lane}"] = digest
                grader = grader or receipt["grader_sha256"]
                assert grader == receipt["grader_sha256"]
                seen = set()
                with gzip.open(path, "rt") as stream:
                    for line in stream:
                        row = json.loads(line)
                        q, j = row["question"], row["sample"]
                        assert (q, j) not in seen and row["seed"] == 1001 + q
                        seen.add((q, j))
                        prompt = hashlib.sha256(json.dumps(row["prompt_ids"]).encode()).hexdigest()
                        assert prompt == panel["prompt_sha256"][year][q]
                        assert row["length"] == len(row["ids"]) <= BUDGETS[-1]
                        hits = [int(row["budget_accuracy"][str(b)]) for b in BUDGETS]
                        assert hits[-1] == row["correct"]
                        counts[name, year_index * 30 + q, j] = hits + [row["length"], int(row["finish"] == "length")]
                        if year_index == 1 and q in (21, 23):
                            tail = row["text"][-2000:].replace(",", "")
                            markers = ["27904", "32768", "109", "128"] if q == 21 else ["139", "140"]
                            audit.append(dict(method=name, question=q+1, sample=j, correct=row["correct"],
                                              denominator_error=q == 21 and row["answer"] == "60671" and
                                              "27904" in tail and "32767" in tail,
                                              mentions_count=q == 21 and "27904" in row["text"].replace(",", ""),
                                              tail_numbers=[s for s in markers if s in tail]))
                assert len(seen) == receipt["rows"]
                assert seen == {(q, j) for q in range(lane, 30, 4) for j in range(12)}
    arrays = {name: np.array([[counts[name, q, j] for j in range(12)] for q in range(60)]) for name in roots}
    for i, data in enumerate(arrays.values()):
        assert np.array_equal(data[:, :, 5].sum(1), expected[:, :, i].reshape(60))
    return arrays, hashes, audit


def selection_check(delta):
    rng = np.random.default_rng(SEED)
    # Under independent within-pair swaps, discordant pairs become random signs.
    discordant = np.abs(delta).sum(axis=1)
    simulated = 2 * rng.binomial(discordant, 0.5, size=(10000, 30)) - discordant
    top = np.sort(simulated, axis=1)[:, -5:].sum(axis=1)
    observed = int(np.sort(delta.sum(axis=1))[-5:].sum())
    train, test = [], []
    for _ in range(10000):
        order = rng.random(delta.shape).argsort(axis=1)
        sample = np.take_along_axis(delta, order, axis=1)
        first = sample[:, :6].sum(axis=1)
        selected = np.argsort(first + rng.random(30))[-5:]
        train.append(first[selected].sum())
        test.append(sample[selected, 6:].sum())
    return dict(observed_top5=observed, swap_median=float(np.median(top)),
                swap_fraction_at_least_observed=float(np.mean(top >= observed)),
                selection_half_mean=float(np.mean(train)), other_half_mean=float(np.mean(test)),
                other_half_fraction_positive=float(np.mean(np.array(test) > 0)))


def analyze(step):
    arrays, hashes, audit = extract(step)
    indices = np.arange(60)
    five = np.isin(indices, np.array(FIVE) + 29)
    groups = {"all": indices >= 0, "aime24": indices < 30, "aime25": indices >= 30,
              "five": five, "other25": (indices >= 30) & ~five,
              "two": np.isin(indices, [51, 53])}
    delta = arrays["lightweight"][30:, :, 5] - arrays["momentum"][30:, :, 5]
    report = dict(step=step, budgets=BUDGETS, seed=SEED, groups={}, shard_sha256=hashes,
                  trace_markers=audit, aime25_selection=selection_check(delta))
    for y, year in enumerate(YEARS):
        groups[year + "_geometry"] = np.isin(indices, np.array(GEOMETRY[year]) + y * 30)
    for group, mask in groups.items():
        report["groups"][group] = {}
        for name, data in arrays.items():
            part = data[mask]
            report["groups"][group][name] = dict(hits=part[:, :, :6].sum((0, 1)).tolist(),
                mean_tokens=float(part[:, :, 6].mean()), capped=int(part[:, :, 7].sum()))
    (HERE / f"behavior-{step}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(step, report["aime25_selection"])
    for key, group in report["groups"].items():
        print(key, [(x["hits"], round(x["mean_tokens"]), x["capped"]) for x in group.values()])


if __name__ == "__main__":
    analyze(10)
    if (HERE / "primary-aime_per_question.csv").is_file():
        analyze(25)

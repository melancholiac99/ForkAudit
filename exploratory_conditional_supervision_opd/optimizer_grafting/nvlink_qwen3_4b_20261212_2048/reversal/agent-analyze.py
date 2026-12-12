"""Paired question-level analysis for the completed 4B optimizer evaluations."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reversal"
ARMS = ("adam10", "momentum10", "adam25", "momentum25")
BUDGETS = (4096, 8192, 16384, 24576, 38912)


def load(arm):
    method, step = arm[:-2], arm[-2:]
    folder = ROOT / f"eval-step{step}"
    rows = defaultdict(list)
    for line in (folder / f"{method}-responses.jsonl").read_text().splitlines():
        rec = json.loads(line)
        rows[rec["year"], rec["question"] + 1].append(rec)
    assert len(rows) == 60 and all({r["sample"] for r in group} == set(range(12)) for group in rows.values())
    raw = json.loads((folder / f"{method}-budget.json").read_text())
    assert raw["samples_per_question"] == 12
    budget_profile = next(iter(raw["arms"].values()))["per_question"]["ever_correct_box"]
    column = {b: raw["budgets"].index(b) for b in BUDGETS}
    output = {}
    for (year, q), group in sorted(rows.items()):
        (gold,) = {r["gold"] for r in group}
        statuses = Counter(
            ("right" if r["correct"] else "wrong") + ("_missing" if not r["answer"] else "_boxed") + "_" + r["stop"]
            for r in group
        )
        stats = dict(correct=sum(r["correct"] for r in group), capped=sum(r["stop"] == "length" for r in group),
                     missing=sum(not r["answer"] for r in group),
                     wrong_box_normal=statuses["wrong_boxed_stop"],
                     wrong_box_cap=statuses["wrong_boxed_length"],
                     mean_length=round(sum(r["length"] for r in group)/12, 1))
        for b, index in column.items():
            stats[f"correct_by_{b}"] = budget_profile[str(year)][q-1][index]
        assert stats["correct_by_38912"] == stats["correct"]
        assert sum(statuses.values()) == 12
        assert stats["correct"] + stats["missing"] + stats["wrong_box_normal"] + stats["wrong_box_cap"] == 12
        output[(year, q)] = (gold, stats)
    return output


def paired_ci(rows, field, question_weighted=False):
    rng = np.random.default_rng(42)
    grouped = [np.array([r[field] for r in rows if r["year"] == year]) / 12 for year in (2024, 2025)]
    draws = [v[rng.integers(len(v), size=(10000, len(v)))].mean(axis=1) for v in grouped]
    weights = [len(v) for v in grouped] if question_weighted else None
    return {"difference_pp": 100 * float(np.average([v.mean() for v in grouped], weights=weights)),
            "ci95_pp": [100 * float(x) for x in np.quantile(np.average(draws, axis=0, weights=weights), [0.025, 0.975])]}


def main():
    values = {arm: load(arm) for arm in ARMS}
    concurrent = json.loads((ROOT / "concurrency25.json").read_text())
    settings = {(r["year"], r["question"]+1): r["max_num_seqs"] for r in concurrent["adam"]}
    assert len(settings) == 60
    rows = []
    for year, q in sorted(settings):
        by_arm = {arm: data[year, q] for arm, data in values.items()}
        (gold,) = {gold for gold, _ in by_arm.values()}
        row = {"year": year, "question": q, "gold": gold}
        for arm, (_, stats) in by_arm.items():
            row.update({f"{arm}_{field}": val for field, val in stats.items()})
        a10, m10, a25, m25 = (by_arm[arm][1]["correct"] for arm in ARMS)
        row.update(adam_gain=a25-a10, momentum_gain=m25-m10, adam_lead10=a10-m10,
                   adam_lead25=a25-m25, lead_swing=(a25-m25)-(a10-m10),
                   adam25_concurrency=settings[year,q])
        for b in BUDGETS:
            row[f"adam25_lead_by_{b}"] = row[f"adam25_correct_by_{b}"] - row[f"momentum25_correct_by_{b}"]
        rows.append(row)
    with (OUT / "agent-per-question.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    results = {}
    for key, keep in (("all", lambda r: True), ("adam25_concurrency64", lambda r:r["adam25_concurrency"]==64)):
        group = [r for r in rows if keep(r)]
        results[key] = {
            "year_breakdown": {y: {
                "questions": len(year_rows),
                "correct": {arm:sum(r[arm+"_correct"] for r in year_rows) for arm in ARMS},
                "adam25_wins_ties_losses": [sum(int(np.sign(r["adam_lead25"]) == sign) for r in year_rows) for sign in (1,0,-1)],
                "lead_swing_votes": sum(r["lead_swing"] for r in year_rows),
                "by_budget": {b:{
                    a:sum(r[f"{a}_correct_by_{b}"] for r in year_rows) for a in ("adam25","momentum25")
                } for b in BUDGETS},
            } for y in (2024,2025) for year_rows in ([r for r in group if r["year"]==y],)},
            "paired": {field:paired_ci(group, field) for field in ("adam_lead10","adam_lead25","lead_swing","adam_gain","momentum_gain", *(f"adam25_lead_by_{b}" for b in BUDGETS))},
            "question_weighted_final": paired_ci(group, "adam_lead25", question_weighted=True),
            "failures": {a:{f:sum(r[a+'_'+f] for r in group) for f in
                           ("correct","capped","missing","wrong_box_normal","wrong_box_cap")} for a in ARMS},
        }
    (OUT / "agent-summary.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()

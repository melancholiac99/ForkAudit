"""Compare paired AIME hit counts at steps 10 and 25 on the same questions."""

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GEOMETRY = {
    "aime24": [1, 5, 6, 10, 13, 14, 16, 18, 25, 28],
    "aime25": [1, 5, 8, 11, 13, 15, 19, 20, 26, 28],
}


def load_counts(prefix, step):
    with (HERE / f"{prefix}-aime_per_question.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 60
    counts = {}
    for row in rows:
        assert int(row["step"]) == step and int(row["samples"]) == 12
        counts[row["year"], int(row["question"])] = [int(row[k]) for k in ("lightweight", "momentum", "graft")]
    return np.array([[counts[year, i] for i in range(30)] for year in GEOMETRY])


def summarize(old, new):
    before = old[:, 0] - old[:, 1]
    after = new[:, 0] - new[:, 1]
    return dict(questions=len(old), hits10=old.sum(axis=0).tolist(), hits25=new.sum(axis=0).tolist(),
                same_sign=int(sum(before * after > 0)), reversed=int(sum(before * after < 0)),
                became_tied=int(sum((before != 0) & (after == 0))),
                new_difference=int(sum((before == 0) & (after != 0))))


def persistence(old, new):
    base = json.loads((HERE.parent / "training/per_question.json").read_text())
    hits = np.array([round(12 * row[0]) for year in GEOMETRY for row in base[year]["Base"]])
    years = np.repeat([0, 1], 30)
    old_sign = np.sign(old[:, :, 0] - old[:, :, 1]).flatten()
    new_sign = np.sign(new[:, :, 0] - new[:, :, 1]).flatten()
    score = int(old_sign @ new_sign)
    rng = np.random.default_rng(20261212)
    results = {"observed": score}
    for label, strata in (("year", years), ("year_and_base", 4 * years + np.digitize(hits, [1, 4, 10]))):
        draws = np.zeros(10000, dtype=int)
        for group in np.unique(strata):
            mask = strata == group
            shuffled = rng.permuted(np.tile(new_sign[mask], (10000, 1)), axis=1)
            draws += shuffled @ old_sign[mask]
        results[label] = dict(mean=float(draws.mean()), interval=np.percentile(draws, [2.5, 97.5]).tolist(),
                              fraction_at_least_observed=float(np.mean(draws >= score)))
    return results


def main():
    old = load_counts("step10", 10)
    new = load_counts("primary", 25)
    result = {"arms": ["lightweight", "momentum", "graft"],
              "persistence": persistence(old, new),
              "overall": summarize(old.reshape(-1, 3), new.reshape(-1, 3))}
    for i, (year, subset) in enumerate(GEOMETRY.items()):
        result[year] = dict(all_questions=summarize(old[i], new[i]),
                            geometry=summarize(old[i, subset], new[i, subset]))
    for label, ids in {"five": [1, 8, 19, 22, 24], "two": [22, 24],
                       "fixed_fusion_losses": [2, 3, 8, 16, 19, 21, 22, 24]}.items():
        mask = np.isin(np.arange(1, 31), ids)
        result["aime25"][label] = dict(one_based_ids=ids,
            selected=summarize(old[1, mask], new[1, mask]),
            remaining=summarize(old[1, ~mask], new[1, ~mask]))
    (HERE / "step25-persistence.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()

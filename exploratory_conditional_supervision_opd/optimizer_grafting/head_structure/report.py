"""Compute paired, fold-stratified finite contrasts from frozen question scores."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def report():
    results = {}
    lines = ["# Output-head finite intervention", "",
             "Means on 32 archived current-prefix questions. All backbone tensors use the native Grafting update.", "",
             "|Step|Head update|Mean objective gain|Fraction of Graft–Adam head gap recovered|",
             "|---|---|---:|---:|"]
    contrasts = []
    for step in (1, 25):
        raw = json.loads((HERE / f"finite{step}.json").read_text())
        arms = {k: np.array(v) for k, v in raw["arms"].items()}
        assert len(arms) == 10 and all(v.shape == (32,) and np.isfinite(v).all() for v in arms.values())
        groups = [[raw["qids"].index(q) for q in fold] for fold in raw["folds"]]
        assert sorted(sum(groups, [])) == list(range(32))
        rng = np.random.default_rng(42)
        draws = np.concatenate([rng.choice(group, (10000, len(group))) for group in groups], axis=1)
        gap = (arms["graft"] - arms["adam_head"]).mean()
        output = {}
        results[str(step)] = output
        for axis in ("row", "column"):
            arms["pseudo_" + axis] = np.mean([arms[f"pseudo_{axis}_{s}"] for s in (20261210,20261211,20261212)], axis=0)
            delta = arms[axis] - arms["pseudo_" + axis]
            bounds = np.quantile(delta[draws].mean(axis=1), [.025, .975])
            output[axis+"_contrast"] = dict(mean=delta.mean(), interval=bounds.tolist(),
                                            folds=[delta[g].mean() for g in groups])
            contrasts.append(f"|{step}|{axis}|{delta.mean():+.8f}|[{bounds[0]:+.8f}, {bounds[1]:+.8f}]|")
        for arm in ("graft","adam_head","row","pseudo_row","column","pseudo_column"):
            value = arms[arm].mean()
            share = (value-arms["adam_head"].mean())/gap if gap > 0 else None
            output[arm] = dict(mean=value, fraction=share)
            fraction = "undefined" if share is None else f"{share:.2%}"
            lines.append(f"|{step}|{arm}|{value:.8f}|{fraction}|")
    lines.extend(["", "|Step|Real minus size-matched random|Mean paired difference|95% question interval|",
                  "|---|---|---:|---|", *contrasts, "",
                  "Bootstrap conditions on the three partitions and the same historical question panel. "
                  "Each random control redistributes coordinates into groups of equal size. "
                  "Row effects include token frequency and row-scale heterogeneity. These comparisons measure one update."])
    (HERE/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    (HERE/"REPORT.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    report()

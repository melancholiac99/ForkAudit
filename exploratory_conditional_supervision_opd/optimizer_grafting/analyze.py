import csv
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
shared = here.parent / "residual_recovery/shared_direction"
high = shared.parent / "high_probability_reversals"


def pack(s):
    return [float(s[0]), *np.quantile(s[1:], [0.025, 0.975]).tolist()]


def contrasts(s):
    c = s["C_graft"] - s["C_adam"]
    a = s["A_graft"] - s["A_adam"]
    return {
        **{k: pack(v) for k, v in s.items()},
        "C_graft_minus_adam": pack(c),
        "A_graft_minus_adam": pack(a),
        "interaction": pack(c - a),
    }


def main():
    rng = np.random.default_rng(42)
    arc = np.load(high / "candidate_scores.npz")
    match = list(csv.DictReader((high / "matches_5pct.csv").open()))
    names = json.loads((high / "results.json").read_text())["questions"]
    loc = np.load(shared / "local_distortion.npz")
    np.testing.assert_array_equal(loc["parent_match"], np.arange(len(match) // 2))
    bad = ((loc["signed_A"] > 0) & (loc["signed_C"] < 0)).all(axis=1)
    qs = np.array([names.index(r["qid"]) for r in match]).reshape(-1, 2)
    dyads, group = np.unique(np.sort(qs, axis=1), axis=0, return_inverse=True)
    counts = rng.multinomial(32, np.full(32, 1 / 32), size=10000)
    bw = np.vstack(
        [np.ones(len(dyads)), counts[:, dyads[:, 0]] * counts[:, dyads[:, 1]]]
    )
    out = {
        "opposed_pairs": int(bad.sum()),
        "all_pairs": len(bad),
        "folds": {},
        "geometry": {},
    }
    draws = []
    raw = {"pair_questions": qs, "opposed": bad}
    for f in (0, 1):
        draw = rng.integers(0, 32, (10000, 32))
        s = {}
        buckets = {"opposed": {}, "all": {}}
        for arm in "AC":
            label = arm + str(f)
            rawgrad = json.loads((here / f"{label}.json").read_text())
            out["geometry"][label] = rawgrad
            with np.load(here / f"{label}.npz") as result:
                state = result["state"]
                meta = arc["meta"][state]
                ids = arc["ids"][state]
                lookup = {tuple(k[:3]): ix for ix, k in enumerate(meta)}
                ix = np.array(
                    [
                        lookup[
                            (names.index(r["qid"]), int(r["archive"]), int(r["depth"]))
                        ]
                        for r in match
                    ]
                )

                def rank(key):
                    hit = ids[ix] == np.array([int(r[key]) for r in match])[:, None]
                    assert (hit.sum(1) == 1).all()
                    return hit.argmax(1)

                i, j = rank("lo"), rank("hi")
                signed = np.sign([float(r["teacher_gap"]) for r in match])
                order = np.argsort(result["questions"])
                sortedq = result["questions"][order]
                if arm == "C":
                    np.testing.assert_array_equal(raw[f"questions{f}"], sortedq)
                raw[f"questions{f}"] = sortedq
                for k, method in enumerate(("adam", "graft")):
                    key = arm + "_" + method
                    v = result["objective"][order, k]
                    s[key] = np.r_[v.sum(), v[draw].sum(1)]
                    raw[label + "_" + method + "_objective"] = v
                    y = (
                        (
                            (
                                result["response"][k, ix, i]
                                - result["response"][k, ix, j]
                            )
                            * signed
                        )
                        .reshape(-1, 2)
                        .mean(1)
                    )
                    raw[label + "_" + method + "_margin"] = y
                    for name, mask in [("opposed", bad), ("all", np.ones_like(bad))]:
                        numer = bw @ np.bincount(
                            group[mask], weights=y[mask], minlength=len(dyads)
                        )
                        den = bw @ np.bincount(group[mask], minlength=len(dyads))
                        assert den.min() > 0
                        buckets[name][key] = numer / den
        fold = {"held_objective": s, **buckets}
        out["folds"][str(f)] = {k: contrasts(v) for k, v in fold.items()}
        draws.append(fold)
    out["fold_average"] = {
        k: contrasts({a: (v + draws[1][k][a]) / 2 for a, v in m.items()})
        for k, m in draws[0].items()
    }
    np.savez_compressed(here / "paired.npz", **raw)
    (here / "results.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

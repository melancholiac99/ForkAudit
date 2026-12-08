import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("adam", "variance", "matched")
COMPARISONS = {"new_minus_adam": (1, 0), "new_minus_matched": (1, 2)}


def summarize():
    rng = np.random.default_rng(42)
    outputs = {}
    objectives = []
    for fold in (0, 1):
        rows = [
            json.loads((HERE / f"fold{fold}_rep{rep}.json").read_text())
            for rep in range(4)
        ]
        for rep, row in enumerate(rows):
            assert (row["fold"], row["rep"]) == (fold, rep)
            assert row["questions"] == rows[0]["questions"]
            assert row["max_block_mismatch"] < 2e-6
        values = np.asarray([row["objectives"] for row in rows])
        assert values.shape == (4, 32, 3)
        totals = values.sum(axis=1)
        table = dict(zip(ARMS, totals.mean(axis=0).tolist()))
        counts = np.sum(
            [row["attenuation_counts_and_squared_errors"] for row in rows], axis=0
        )
        table.update(
            moves=np.mean([row["actual_moves"] for row in rows], axis=0).tolist(),
            per_seed_objective=totals.tolist(),
            strong_fraction=float(counts[0, 0] / counts[:, 0].sum()),
            ordinary_step_coordinate_mse=(counts[:, 1] / counts[:, 0]).tolist(),
        )
        outputs[str(fold)] = table
        objectives.append(values)
    values = np.stack(objectives)
    samples = rng.integers(0, 32, (2, 10000, 32))
    aggregate = {}
    for name, (left, right) in COMPARISONS.items():
        delta = values[:, :, :, left] - values[:, :, :, right]
        pooled = []
        for fold in (0, 1):
            d = delta[fold]
            seed_totals = d.sum(axis=1)
            boot = d.mean(axis=0)[samples[fold]].sum(axis=1)
            outputs[str(fold)][name] = dict(
                mean=float(seed_totals.mean()),
                draws=seed_totals.tolist(),
                mc_se=float(seed_totals.std(ddof=1) / 2),
                prompt_ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
            )
            pooled.append(boot)
        aggregate[name] = dict(
            mean=float(delta.sum(axis=-1).mean()),
            prompt_ci95=np.quantile(np.mean(pooled, axis=0), [0.025, 0.975]).tolist(),
        )
    captured = {
        arm: float(values[:, :, :, i].sum(axis=2).mean()) for i, arm in enumerate(ARMS)
    }
    return dict(folds=outputs, mean_objective=captured, paired=aggregate)


if __name__ == "__main__":
    (HERE / "results.json").write_text(
        json.dumps(summarize(), indent=2, allow_nan=False) + "\n"
    )

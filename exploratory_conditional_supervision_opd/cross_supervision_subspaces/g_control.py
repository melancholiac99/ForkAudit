"""Post-hoc functional control for the strongest individual geometric baseline."""
import gzip
import json
import math
import numpy as np
import torch

from evaluate import behavior, load_model, prepare_panel
from geometry import cross, spectrum
from weights import HERE, Weights


@torch.no_grad()
def main():
    torch.set_float32_matmul_precision("highest")
    weights = Weights(["A", "B", "G"])
    model = load_model("Base")
    rows = prepare_panel()
    results = {}
    # Keeping low-rank factors in RAM avoids repeated eigendecompositions.
    projections = {}
    for name, param in model.named_parameters():
        if param.ndim != 2:
            continue
        base = weights.get("B", name).float()
        axes, _ = spectrum(weights.get("G", name) - base)
        core = cross(axes, weights.get("A", name) - base, 16)
        projections[name] = tuple(x.cpu().contiguous() for x in (axes[0][:, :16], core, axes[1][:, :16]))

    with gzip.open(HERE / "matrix_results.jsonl.gz", "rt") as src:
        records = {r["name"]: r for r in map(json.loads, src)}
    for arm in ("G", "G_matched"):
        norm_sq = 0.
        for name, param in model.named_parameters():
            if param.ndim != 2:
                continue
            left, core, right = projections[name]
            info = records[name]["transfer"]["A_16"]
            assert math.isclose(core.square().sum().item(), info["G"], rel_tol=1e-4)
            factor = math.sqrt(info["oracle"] / info["G"]) if arm == "G_matched" else 1.
            base = weights.get("B", name).float().to(param.device)
            param.copy_(base + (left.cuda() @ (factor * core.cuda())) @ right.cuda().T)
            norm_sq += sum(float(x.double().square().sum()) for x in (param-base).flatten().split(1 << 20))
        metrics, _ = behavior(model, rows)
        results[arm] = dict(norm=math.sqrt(norm_sq), metrics=metrics)
    panel = json.loads((HERE / "panel.json").read_text())
    draw = np.random.default_rng(42).integers(0, 48, (10000, 48))
    for arm, ref in (("G", "common"), ("G_matched", "matched")):
        diff = np.asarray(results[arm]["metrics"]) - np.asarray(panel[ref]["metrics"])
        results[arm]["mean"] = np.mean(results[arm]["metrics"], axis=0).tolist()
        results[arm]["difference_from_consensus"] = diff.mean(0).tolist()
        results[arm]["paired_ci"] = np.quantile(diff[draw].mean(1), [.025,.975], axis=0).tolist()
    (HERE / "g_control.json").write_text(json.dumps(results, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

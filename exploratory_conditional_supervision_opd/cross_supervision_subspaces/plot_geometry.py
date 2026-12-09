"""Draw energy-weighted block spectra and the paired fixed-span intervention."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
summary = json.loads((root / "geometry_summary.json").read_text())["blocks"]
panel = json.loads((root / "panel.json").read_text())
fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), layout="constrained")
for arm in "ACGFR":
    total = 0.
    cum = np.zeros(128)
    for file in sorted((root / "spectra").glob("layer*.npz")):
        with np.load(file) as archive:
            for key in archive.files:
                if key.endswith("/" + arm):
                    energy = archive[key].astype(float) ** 2
                    total += energy.sum()
                    cum += np.cumsum(energy[:128])
    axes[0].plot(np.arange(1, 129), 100 * cum / total, label=arm)
axes[0].set(xlabel="Singular rank", ylabel="Cumulative block energy (%)", xscale="log",
            title="Weight change from Base")
axes[0].legend(ncols=3, fontsize=8)
labels = ["B", "F", "R", "C", "common", "G", "oracle"]
vals = [summary["transfer"]["A_16"][key]["total"] * 100 for key in labels]
axes[1].barh(["Base", "F", "R", "C", "Consensus", "G", "A"], vals, color="#318478")
axes[1].set(xlabel="Captured A energy (%)", title="Rank-16 bases")
def gain(arm):
    return np.array(panel[arm]["metrics"])[:, 0]
comparisons = [("high", "low"), ("high", "plain"), ("low", "plain")]
draw = np.random.default_rng(42).integers(0, 48, (10000, 48))
for i, (a, b) in enumerate(comparisons):
    diff = gain(a) - gain(b)
    lower, upper = np.quantile(diff[draw].mean(1), [0.025, 0.975])
    axes[2].plot([lower, upper], [i, i], color="#78364b")
    axes[2].scatter(diff.mean(), i, color="#78364b")
axes[2].axvline(0, linewidth=.8, color="gray")
axes[2].set(yticks=range(3), yticklabels=["High − low", "High − original", "Low − original"],
            xlabel="Difference in MSE gain", title="Rank-64 intensity, paired 95% CI", ylim=(2.5,-.5))
fig.savefig(root / "geometry.png", dpi=150)

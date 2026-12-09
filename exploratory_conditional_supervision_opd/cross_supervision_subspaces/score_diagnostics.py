"""Describe what the preregistered minimum-support score actually measures."""
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

root = Path(__file__).resolve().parent
sources = "CGFR"
limiting = Counter()
choices = Counter()
correlations = []
low_high = 0
count = 0
with gzip.open(root / "matrix_results.jsonl.gz", "rt") as stream:
    for row in map(json.loads, stream):
        if ".layers." not in row["name"]:
            continue
        b = np.asarray([row["modes"][s][16:64] for s in sources])
        score = b.min(axis=0)
        count += score.size
        for i in b.argmin(axis=0):
            limiting[sources[i]] += 1
        # Bottom quartile of A energy (ranks 53–64) vs top quartile of support.
        top = np.argsort(-score, kind="stable")[:12]
        low_high += int((top >= 36).sum())
        # Conventional relative dispersion compared to common signed support.
        dispersion = b.std(0) / np.sqrt(np.mean(b * b, axis=0))
        correlations.append(spearmanr(score, -dispersion).statistic)
        for s, values in zip(sources, b):
            choices[s] += int((values.reshape(-1, 3).argmax(1) == score.reshape(-1, 3).argmax(1)).sum())
out = dict(n_modes=count, n_triplets=count//3, limiting_source=dict(limiting),
           local_high_choice_matches_single_source=dict(choices),
           bottom_energy_top_support_quartile=low_high, n_bottom_quartile=count//4,
           median_rho_support_vs_negative_relative_dispersion=float(np.median(correlations)))
(root / "score_diagnostics.json").write_text(json.dumps(out, indent=2) + "\n")

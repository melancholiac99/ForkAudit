"""Hold native A axes fixed and round C/G to F/R storage precision."""
from collections import Counter
import gzip
import json
import numpy as np
import torch
from weights import CACHE, HERE, Weights


def main():
    sources = "CGFR"
    weights = Weights(["B", "C", "G"])
    limiting = Counter()
    matches = selections = 0
    with gzip.open(HERE / "matrix_results.jsonl.gz", "rt") as src:
        for row in map(json.loads, src):
            name = row["name"]
            if ".layers." not in name:
                continue
            base = weights.get("B", name).float()
            axes = torch.load(CACHE / "rows" / (name + ".pt"), mmap=True)["axes64"]
            left, right = (x[:, 16:] for x in axes)
            coefficients = {s: np.array(row["modes"][s][16:64]) for s in sources}
            for s in "CG":
                rounded = weights.get(s, name).bfloat16().float() - base
                coefficients[s] = ((left * (rounded @ right)).sum(0) / rounded.norm()).numpy()
            values = np.array([coefficients[s] for s in sources])
            chosen = np.argmin(values, axis=0)
            limiting.update(sources[i] for i in chosen)
            highest = np.argmin(-values.min(0).reshape(16, 3), axis=1)
            original = (np.asarray(row["stable_tail"]) - 17) % 3
            matches += int((highest == original).sum())
            selections += len(original)
    out = dict(limiting_source=dict(limiting), local_high_unchanged=matches, triplets=selections)
    (HERE / "precision_control.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()

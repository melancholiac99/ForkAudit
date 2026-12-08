"""Measure the A/C disagreement directly after each candidate optimizer."""

import json
import torch

from replay import HERE, block, engine, shards, step


@torch.no_grad()
def main():
    model = engine.setup()
    results = []
    for fold in (0, 1):
        labels = [arm + str(fold) for arm in ("A", "C")]
        parts = [shards(label) for label in labels]
        clips = [
            json.loads((HERE / (label + ".json")).read_text())["clip"]
            for label in labels
        ]
        energy = torch.zeros(3, 3, dtype=torch.float64, device="cuda")
        for name, p in model.named_parameters():
            gradients = [block(part, name, p) for part in parts]
            moves = [step(p, g, c)[:2] for g, c in zip(gradients, clips)]
            for row, (left, right) in enumerate([gradients, *zip(*moves)]):
                for a, b, base in zip(
                    left.flatten().split(1048576),
                    right.flatten().split(1048576),
                    p.flatten().split(1048576),
                ):
                    if row:
                        a, b = a - base, b - base
                    a, b = a.double(), b.double()
                    energy[row] += torch.stack(
                        (a.square().sum(), b.square().sum(), torch.dot(a, b))
                    )
            del gradients, moves, left, right
        result = {}
        for name, (aa, cc, ac) in zip(("gradient", "adam", "graft"), energy.tolist()):
            result[name] = dict(
                relative_error=((aa + cc - 2 * ac) / aa) ** 0.5,
                cosine=ac / (aa * cc) ** 0.5,
            )
        results.append(result)
    (HERE / "disagreement.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

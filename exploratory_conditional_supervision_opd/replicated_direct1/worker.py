import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(EXP / "optimizer_grafting"), str(EXP / "sparse_preference")]
from replay import data, engine, lp, objective
from sparse import draw, signal

SCRATCH = Path("/mnt/data4/ForkAudit/replicated-direct1")
ARMS = ("adam", "variance", "matched")
CHUNK = 1048576


def gradient(model, sources, seed):
    ranks = (
        None
        if seed is None
        else draw(torch.cat([x["lp"] for x in sources]), seed).split(
            [len(x["lp"]) for x in sources]
        )
    )
    for i, x in enumerate(sources):
        if ranks is None:
            adv = x["a"]
        else:
            rank = ranks[i]
            feedback = (x["lq"] - x["lp"]).gather(1, rank)
            adv = signal(x["lp"], rank, feedback, "Direct-1")
        engine.accumulate(model, dict(x, c=adv))
    return engine.collect(model)


def save_grad(g, path):
    path.mkdir(parents=True, exist_ok=True)
    for name in list(g):
        torch.save(g.pop(name).cpu(), path / (name + ".pt"))


def chunks(path, name):
    return (
        torch.load(path / (name + ".pt"), mmap=True, map_location="cpu")
        .flatten()
        .split(CHUNK)
    )


def directions(first, second, clip):
    mean = (first + second) * (0.5 * clip)
    diff = (first - second) * (0.5 * clip)
    return mean / (mean.abs() + 1e-8), mean / (
        (mean.square() + diff.square()).sqrt() + 1e-8
    )


@torch.no_grad()
def updates(model, g2, first_dir, ref_dir, refnorm):
    ss = torch.zeros((), device="cuda", dtype=torch.float64)
    for name, second in g2.items():
        for a, b in zip(
            chunks(first_dir, name), second.flatten().split(CHUNK), strict=True
        ):
            ss += ((a.cuda() + b) * 0.5).norm(dtype=torch.float64).square()
    norm = ss.sqrt().item()
    clip = min(1.0, 1 / (norm + 1e-6))
    refclip = min(1.0, 1 / (refnorm + 1e-6))
    params = [{}, {}, {}]
    energy = torch.zeros(3, device="cuda", dtype=torch.float64)
    totals = torch.zeros((2, 2), device="cuda", dtype=torch.float64)
    worst = 0.0
    for name, p in model.named_parameters():
        sc = g2.pop(name).flatten().split(CHUNK)
        fc = chunks(first_dir, name)
        rc = chunks(ref_dir, name)
        arm = [torch.empty_like(p) for _ in ARMS]
        norms = torch.zeros(2, dtype=torch.float64, device="cuda")
        for a, b in zip(fc, sc, strict=True):
            u, v = directions(a.cuda(), b, clip)
            norms += torch.stack(
                [
                    u.norm(dtype=torch.float64).square(),
                    v.norm(dtype=torch.float64).square(),
                ]
            )
        scale = (norms[1] / norms[0]).sqrt().item() if norms[0].item() else 0.0
        matchednorm = torch.zeros_like(ss)
        for j, (a, b, ref, base) in enumerate(
            zip(fc, sc, rc, p.flatten().split(CHUNK), strict=True)
        ):
            u, v = directions(a.cuda(), b, clip)
            matched = u * scale
            matchednorm += matched.norm(dtype=torch.float64).square()
            ref = ref.cuda() * refclip
            ref = ref / (ref.abs() + 1e-8)
            active = u != 0
            strong = active & (v.abs() < 0.5 * u.abs())
            sq = (u - ref).square()
            for cls, mask in enumerate((strong, active & ~strong)):
                totals[cls, 0] += mask.sum()
                totals[cls, 1] += (sq * mask).sum(dtype=torch.float64)
            for k, move in enumerate((u, v, matched)):
                dst = arm[k].flatten().narrow(0, j * CHUNK, len(base))
                torch.mul(base, 1.0 - 1e-6 * 0.01, out=dst)
                dst.add_(move, alpha=1e-6)
                energy[k] += (dst - base).norm(dtype=torch.float64).square()
        worst = max(
            worst,
            abs(float(matchednorm.sqrt() - norms[1].sqrt()))
            / max(1.0, float(norms[1].sqrt())),
        )
        for dest, part in zip(params, arm):
            dest[name] = part
    assert worst < 2e-6
    return params, dict(
        gradient_norm=norm,
        clip=clip,
        actual_moves=energy.sqrt().tolist(),
        max_block_mismatch=worst,
        attenuation_counts_and_squared_errors=totals.tolist(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fold", type=int)
    ap.add_argument("reps", nargs="*", type=int)
    args = ap.parse_args()
    fold = args.fold
    model = engine.setup()
    rows = data.load()
    split = json.loads(
        (EXP / "functional_only/cross_prompt_gradient/results.json").read_text()
    )["split"]
    src = [x for x, s in zip(rows, split, strict=True) if s["fold"] == fold]
    held = [x for x, s in zip(rows, split, strict=True) if s["fold"] != fold]
    assert len(src) == len(held) == 32
    ref = SCRATCH / f"ref{fold}"
    if not args.reps:
        g = gradient(model, src, None)
        norm = engine.norm(g)
        save_grad(g, ref)
        (ref / "norm.json").write_text(json.dumps(norm))
        print("reference complete", fold, norm, flush=True)
        return
    base = dict(model.named_parameters())
    with torch.no_grad():
        old = [lp(model, base, x).cpu() for x in held]
    for rep in args.reps:
        start = time.monotonic()
        first = SCRATCH / f"first{fold}_{args.reps[0]}"
        save_grad(gradient(model, src, 3101 + 2 * rep), first)
        g2 = gradient(model, src, 3102 + 2 * rep)
        deadline = time.monotonic() + 600
        while not (ref / "norm.json").exists():
            if time.monotonic() > deadline:
                raise TimeoutError(f"Missing completed reference gradient: {ref}")
            time.sleep(2)
        pars, info = updates(
            model, g2, first, ref, json.loads((ref / "norm.json").read_text())
        )
        obj = []
        with torch.no_grad():
            for x, oldlp in zip(held, old):
                a = x["a"].cuda().double()
                obj.append(
                    [
                        float(
                            (
                                objective((lp(model, p, x) - oldlp.cuda()).double(), a)
                                - a
                            ).sum()
                            * x["coeff"]
                        )
                        for p in pars
                    ]
                )
        del pars
        info.update(
            fold=fold,
            rep=rep,
            questions=[x["q"] for x in held],
            objectives=obj,
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        assert np.isfinite(obj).all()
        path = HERE / f"fold{fold}_rep{rep}.json"
        path.with_suffix(".partial").write_text(json.dumps(info, indent=2) + "\n")
        path.with_suffix(".partial").replace(path)
        print("complete", fold, rep, np.sum(obj, axis=0), flush=True)


if __name__ == "__main__":
    main()

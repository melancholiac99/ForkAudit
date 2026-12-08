"""Exact one-position repairs with paired, reset AdamW updates."""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "c_training_sources"
sys.path.insert(0, str(SOURCE))
from data import load, save
from engine import first_step, getgrad, rawscore, setup

COLUMNS = "q t i j signed_A signed_C teacher base corrupted full_A isolated_C missing isolated_A repaired".split()
SCRATCH = Path(os.environ.get("OPD_REPAIR_SCRATCH", "/dev/shm/opd-c-local-repair"))

def pairs(x, targets):
    records = []
    for t in np.unique(targets[:, 1]).astype(int):
        p = x["lp"][t].double().exp()
        a, c = (x[key][t].double() for key in ("a", "c"))
        ga, gc = a - p*a.sum(), c - p*c.sum()
        for i, j in torch.triu_indices(16, 16, 1).T.tolist():
            if min(p[i], p[j]) < .05:
                continue
            if x["lq"][t,i] < x["lq"][t,j]:
                i, j = j, i
            teacher = float(x["lq"][t,i] - x["lq"][t,j])
            if teacher <= np.log(1.25) or ga[i] <= ga[j]:
                continue
            records.append([x["q"], t, int(x["ids"][t,i]), int(x["ids"][t,j]),
                            float(ga[i]-ga[j]), float(gc[i]-gc[j]), teacher])
    out = np.asarray(records)
    observed = {tuple(r[:4]) for r in out if r[5] < 0}
    assert observed == {tuple(r[:4]) for r in targets}
    return out

@torch.no_grad()
def score(model, params, x, records):
    rows = x["pred"][records[:,1].astype(int)].cuda()
    ids = torch.as_tensor(records[:,2:4].copy(), device="cuda", dtype=torch.long)
    return rawscore(model, params, x, rows, ids).cpu().double().numpy()

def calculate(model, x, targets):
    params = dict(model.named_parameters())
    xa = dict(x, c=x["a"])
    rec = pairs(x, targets)
    base = score(model, params, x, rec)
    def step(g, sub):
        return score(model, first_step(params, g), x, sub)
    full_a = step(getgrad(model, xa), rec)
    gq = getgrad(model, x)
    corrupted = step(gq, rec)
    rest = np.empty((len(rec), 4))
    for t in np.unique(rec[:,1]).astype(int):
        take = rec[:,1] == t
        sub = rec[take]
        gm = getgrad(model, x, t)
        rest[take,0] = step(gm, sub)
        for name, value in gm.items():
            value.neg_().add_(gq[name])
        rest[take,1] = step(gm, sub)
        ga = getgrad(model, xa, t)
        rest[take,2] = step(ga, sub)
        for name in gm:
            gm[name].add_(ga[name])
        del ga
        rest[take,3] = step(gm, sub)
        del gm
    return np.column_stack((rec, base, corrupted, full_a, rest))

def main(rank):
    SCRATCH.mkdir(exist_ok=True)
    start = time.monotonic()
    model = setup()
    data = load()
    targets = np.load(SOURCE/"targets.npz")["targets"]
    targets = targets[targets[:,4] == 1]
    for x in data[rank::4]:
        q = x["q"]
        target = targets[targets[:,0] == q]
        dest = SCRATCH/f"q{q:02d}.npz"
        if not len(target):
            continue
        if not dest.exists():
            rows = calculate(model, x, target)
            assert np.isfinite(rows).all() and rows.shape[1] == len(COLUMNS)
            tmp = dest.with_suffix(".partial.npz")
            np.savez_compressed(tmp, rows=rows)
            tmp.replace(dest)
        print(q, round(time.monotonic()-start, 2), flush=True)
    save(SCRATCH/f"worker{rank}.json", dict(seconds=time.monotonic()-start,
         gpu=torch.cuda.get_device_name(),peak_bytes=torch.cuda.max_memory_allocated()))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rank", type=int, choices=range(4))
    main(p.parse_args().rank)

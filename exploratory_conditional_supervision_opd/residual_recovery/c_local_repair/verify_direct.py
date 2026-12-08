"""Recompute both edited trajectories by editing advantages before a single backward."""
import numpy as np
import torch
from run import HERE, SCRATCH, COLUMNS, load, setup, getgrad, first_step, score
from data import save

def main():
    model = setup()
    x = load()[0]
    rows = np.load(SCRATCH/"q00.npz")["rows"]
    t = int(rows[:,1].min())
    subset = rows[rows[:,1]==t]
    params = dict(model.named_parameters())
    checks = {}
    for arm in ("missing","repaired"):
        a = x["c"].clone()
        a[t] = 0 if arm=="missing" else x["a"][t]
        g = getgrad(model, dict(x,c=a))
        z = score(model, first_step(params,g), x, subset)
        del g
        diff = np.abs(z-subset[:,COLUMNS.index(arm)])
        checks[arm] = dict(max_absolute_margin_error=float(diff.max()),
                           primary_replay=z.tolist())
        assert diff.max()<.002
    save(HERE/"direct_check.json",dict(prompt=0,position=t,checks=checks,
         explanation="Direct edited-advantage backward vs additive gradient construction; identical optimizer."))
if __name__=="__main__":
    main()

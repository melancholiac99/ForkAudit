"""Finite OPD objective with a single output-head intervention."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "block_transfer"))
from measure import BASE, ROOT, current_rows, dump, inputs, load_net, logp, objective, snapshots

SEEDS = (20261210, 20261211, 20261212)
HEAD = "lm_head.weight"


def norm(x, dim=None):
    return torch.linalg.vector_norm(x, dim=dim, dtype=torch.float64)


def grouped(graft, adam, axis, order=None):
    width = graft.shape[1] if axis == "row" else graft.shape[0]

    def view(x):
        if order is not None:
            return x.flatten()[order].view(-1, width)
        return x if axis == "row" else x.T

    target = norm(view(graft), 1)
    source = view(adam)
    lengths = norm(source, 1)
    assert not ((lengths == 0) & (target != 0)).any()
    result = source * (target / lengths.masked_fill(lengths == 0, 1)).to(source.dtype)[:, None]
    torch.testing.assert_close(norm(result, 1), target, rtol=2e-6, atol=1e-15)
    if order is None:
        return result if axis == "row" else result.T
    out = torch.empty_like(adam)
    out.view(-1)[order] = result.flatten()
    return out


@torch.no_grad()
def run(step):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    graft, old, adam, mom, var = snapshots(step, "cuda")
    meta = json.loads((ROOT / f"formal/snapshots/{step}/0.json").read_text())
    model = load_net(BASE, "cuda")
    params = dict(model.named_parameters())
    head = params[HEAD]
    assert head.data_ptr() != model.get_input_embeddings().weight.data_ptr()
    for name, param in params.items():
        param.copy_(old.get_parameter(name))
    rows = current_rows(model, inputs(), step)
    teacher = load_net(BASE.parent / "teacher", "cuda")
    panel = []
    for row in rows:
        p, ix = logp(model, row).topk(16)
        q = logp(teacher, row).gather(1, ix)
        panel.append((p, ix, p.double().softmax(1) * (q-p).double()))
    del teacher
    for name, param in params.items():
        param.copy_(graft.get_parameter(name))
    ref = json.loads((HERE.parent / "amplitude_permutation" / f"finite{step}.json").read_text())
    assert ref["qids"] == [str(r["qid"]) for r in rows]
    record = dict(step=step, folds=ref["folds"], qids=ref["qids"], arms={})
    def score(name):
        gains = []
        for row, (p, ix, adv) in zip(rows, panel):
            shift = (logp(model, row).gather(1, ix)-p).double()
            gains.append((objective(shift, adv)-adv).sum(1).mean().item())
        if name == "graft":
            np.testing.assert_allclose(gains, ref["arms"]["graft"]["gains"], atol=1e-6, rtol=1e-4)
        record["arms"][name] = gains
        dump(HERE / f"finite{step}.json", record)
        print(step, name, np.mean(gains), flush=True)
    score("graft")
    head.copy_(adam.get_parameter(HEAD))
    score("adam_head")
    b1, b2 = meta["betas"]
    m = -mom.get_parameter(HEAD).cuda()
    a = m / (1-b1**step) / (var.get_parameter(HEAD).cuda().sqrt() / (1-b2**step)**0.5 + meta["eps"])
    a.mul_(meta["lr"])
    g = m * (norm(a)/norm(m)).item()
    origin = old.get_parameter(HEAD).cuda() * (1-meta["lr"]*meta["wd"])
    for seed in (None, *SEEDS):
        order = None
        if seed is not None:
            rng = torch.Generator(device="cuda").manual_seed(seed)
            order = torch.randperm(a.numel(), generator=rng, device="cuda", dtype=torch.int32)
        for axis in ("row", "column"):
            direction = grouped(g, a, axis, order)
            torch.testing.assert_close(norm(direction), norm(g), rtol=2e-6, atol=1e-15)
            torch.add(origin, direction, out=head)
            score(axis if seed is None else f"pseudo_{axis}_{seed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=[1, 25], type=int)
    run(parser.parse_args().step)

"""Frozen 2x2 direction replay; no training, no changes to original results.

SGD/Momentum and RMSProp-style/AdamW are direction labels, not standalone
optimizer trajectories. All arms share the updated Adam second-moment
denominator (where used), Adam logical-tensor radii and decoupled decay.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

METHODS = ("sgd", "momentum", "precond_grad", "adam")
ANCHORS = (("base", 0), ("adam", 10), ("graft", 10),
           ("adam", 25), ("graft", 25))
CHUNK = 1 << 20
PANEL_SHA = "5c5b1bbc342cdf0d62ba4a46c8cf7253e491d23263aa7aeabaf549a7487d6f0b"
ROOT = Path(__file__).resolve().parent
CONTRASTS = {
    "momentum_without_preconditioning": (-1, 1, 0, 0),
    "momentum_with_preconditioning": (0, 0, -1, 1),
    "remove_preconditioning_without_momentum": (1, 0, -1, 0),
    "remove_preconditioning_with_momentum": (0, 1, 0, -1),
    "interaction": (-1, 1, 1, -1),
}


def squared_norm(x):
    result = torch.zeros((), device=x.device, dtype=torch.float64)
    for part in x.reshape(-1).split(CHUNK):
        result += part.double().square().sum()
    return result


@torch.no_grad()
def direction(g, m, v, group, step, method):
    """m/v are private scratch buffers, advanced with the same clipped g."""
    beta1, beta2 = group["betas"]
    bias1 = 1 - beta1 ** (step + 1)
    bias2 = (1 - beta2 ** (step + 1)) ** 0.5
    m.lerp_(g, 1 - beta1)
    v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
    denom = v.sqrt_().div_(bias2).add_(group["eps"])
    adam = (m / bias1) / denom
    radius = squared_norm(adam).sqrt()
    if method == "adam":
        return adam, radius, m, denom, bias1
    raw = {"sgd": lambda: g, "momentum": lambda: m,
           "precond_grad": lambda: g / denom}[method]()
    raw_norm = squared_norm(raw).sqrt()
    if raw_norm.item() == 0 and radius.item() != 0:
        raise RuntimeError("Nonzero Adam radius but zero candidate direction; "
                           "exact norm matching is undefined. Do not silently skip.")
    scale = torch.where(raw_norm > 0, radius / raw_norm, 0)
    return raw * scale.to(raw.dtype), radius, m, denom, bias1


@torch.no_grad()
def apply(params, initial, gradients, held_gradients, group, states, step, method):
    device = initial[0].device
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    errors = []
    lr = group["lr"]
    decay = 1 - lr * group["weight_decay"]
    for (name, p), before, gc, hc in zip(
            params, initial, gradients, held_gradients, strict=True):
        g = gc.to(device).reshape(-1)
        h = hc.to(device).reshape(-1)
        if step:
            m, v = [
                torch.cat([piece[key].narrow(0, start, n).to(device)
                           for piece, start, n in states[name]])
                for key in ("exp_avg", "exp_avg_sq")
            ]
        else:
            m, v = torch.zeros_like(g), torch.zeros_like(g)
        try:
            d, radius, m, denom, bias1 = direction(g, m, v, group, step, method)
        except RuntimeError as exc:
            raise RuntimeError(f"{name}: {exc}") from exc
        norm = squared_norm(d).sqrt()
        err = torch.where(radius > 0, (norm - radius).abs() / radius, norm)
        errors.append(err)
        # Retain the original replay's exact AdamW and Graft assignment order.
        p.copy_(before).mul_(decay)
        if method == "adam":
            p.view(-1).addcdiv_(m, denom, value=-lr / bias1)
        else:
            p.view(-1).add_(d, alpha=-lr)
        p.grad = None
        # Positive cosine means the proposed descent step aligns with the
        # held-out LOSS gradient. Use the adaptive direction before decay.
        for u, w, x, y in zip(d.split(CHUNK), h.split(CHUNK),
                              p.view(-1).split(CHUNK),
                              before.view(-1).split(CHUNK), strict=True):
            u, w = u.double(), w.double()
            sums[0] += (u * w).sum()
            sums[1] += u.square().sum()
            sums[2] += w.square().sum()
            sums[3] += (x.double() - y.double()).square().sum()
        del g, h, d, m, v, denom, radius, norm, err
    maximum = torch.stack(errors).max().item()
    assert maximum < 2e-6, maximum
    dot, d2, h2, move2 = sums.tolist()
    if not all(math.isfinite(x) for x in (dot, d2, h2, move2)) or min(d2, h2, move2) <= 0:
        raise RuntimeError("Invalid global direction or displacement")
    return dict(move=math.sqrt(move2), adaptive_radius=lr * math.sqrt(d2),
                held_gradient_cosine=dot / math.sqrt(d2 * h2),
                max_tensor_adaptive_norm_error=maximum)


def aggregate(folds):
    """Token-weighted estimand; stratified paired question bootstrap."""
    rng = np.random.default_rng(42)
    coeffs = np.asarray(list(CONTRASTS.values()), dtype=np.float64)
    sums = np.zeros(len(METHODS))
    boot_sums = np.zeros((10000, len(METHODS)))
    boot_tokens = np.zeros(10000)
    tokens_total = 0
    fold_gains = []
    for fold in folds:
        rows = fold["rows"]
        scores = np.asarray([[r[m] for m in METHODS] for r in rows], dtype=np.float64)
        tokens = np.asarray([r["tokens"] for r in rows])
        assert scores.shape == (16, 4) and (tokens > 0).all()
        assert np.isfinite(scores).all()
        fold_gains.append(dict(zip(METHODS, (scores.sum(0) / tokens.sum()).tolist())))
        sums += scores.sum(0)
        tokens_total += tokens.sum()
        draw = rng.integers(0, len(rows), size=(10000, len(rows)))
        boot_sums += scores[draw].sum(1)
        boot_tokens += tokens[draw].sum(1)
    means = sums / tokens_total
    effects = means @ coeffs.T
    samples = (boot_sums / boot_tokens[:, None]) @ coeffs.T
    limits = np.percentile(samples, [2.5, 97.5], axis=0).T
    return dict(gains=dict(zip(METHODS, means.tolist())), fold_gains=fold_gains,
                contrasts={name: dict(delta=float(effect), ci95=ci.tolist())
                           for name, effect, ci in zip(CONTRASTS, effects, limits, strict=True)})


def run(run_dir, arm, step, out):
    import replay as original

    assert (arm, step) in ANCHORS
    panel_bytes = (run_dir / "eval-step10" / "panel.json").read_bytes()
    panel = json.loads(panel_bytes)
    panel_sha = hashlib.sha256(panel_bytes).hexdigest()
    assert panel_sha == PANEL_SHA
    assert len(panel) == len({r["qid"] for r in panel}) == 32
    assert sum(len(r["answer"]) for r in panel) == 44686
    layout = json.loads((ROOT / "layout.json").read_text())
    old = next(x for x in json.loads((ROOT / "results.json").read_text())
               if (x["anchor"], x["checkpoint"]) == (arm, step))
    assert old["panel_sha256"] == panel_sha
    torch.set_float32_matmul_precision("highest")
    if step:
        source = run_dir / f"eval-step{step}" / f"{arm}-fp32"
        model = original.model_path(f"{arm}-{step}-fp32", source)
        folder = (run_dir / f"{arm}-{10 if step == 10 else 50}" /
                  "checkpoints" / f"global_step_{step}" / "actor")
        group, states = original.optimizer_shards(folder, layout, step)
    else:
        name = "Qwen3-1.7B-boot"
        model = original.model_path(name, original.ASSETS / name)
        group = dict(betas=(0.9, 0.999), eps=1e-8, lr=1e-6, weight_decay=0.01)
        states = {}
    assert tuple(group["betas"]) == tuple(old["betas"])
    assert group["lr"] == old["lr"] and group["eps"] == old["eps"]
    assert group["weight_decay"] == old["weight_decay"]
    net = original.load_model(model, "cuda", torch.float32)
    frozen = torch.load(ROOT / "frozen.pt", weights_only=True, map_location="cpu")
    assert frozen["panel_sha256"] == panel_sha
    fixed = [(row, torch.tensor([row["prompt"] + row["answer"]], device="cuda"),
              ref.cuda(), ids.cuda(), advantage.cuda())
             for row, (ref, ids, advantage) in zip(panel, frozen["rows"], strict=True)]
    order = sorted(range(len(fixed)), key=lambda i: (len(panel[i]["answer"]), panel[i]["qid"]))
    fold_ids = tuple(tuple(sorted(order[f::2])) for f in (0, 1))
    params = list(net.named_parameters())
    assert dict((n, p.numel()) for n, p in params) == dict(x for items in layout for x in items)
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    initial = [p.detach().clone() for _, p in params]
    with torch.no_grad():
        baseline = {i: original.objective_sum(net, seq, row, ref, ids, a).item()
                    for i, (row, seq, ref, ids, a) in enumerate(fixed)}
    gradients = []
    grad_norms = []
    for f, indices in enumerate(fold_ids):
        original.restore(params, initial)
        n = sum(len(panel[i]["answer"]) for i in indices)
        assert [panel[i]["qid"] for i in indices] == old["folds"][f]["source_questions"]
        for i in indices:
            row, seq, ref, ids, a = fixed[i]
            (-original.objective_sum(net, seq, row, ref, ids, a) / n).backward()
        norm = torch.nn.utils.clip_grad_norm_(
            [p for _, p in params], 1., error_if_nonfinite=True).item()
        assert norm > 0
        assert math.isclose(norm, old["folds"][f]["source_grad_norm"], rel_tol=1e-3, abs_tol=1e-7), (
            "Historical source gradient mismatch", norm, old["folds"][f]["source_grad_norm"])
        # CPU caches avoid keeping four full candidate models on the GPU.
        gradients.append([p.grad.detach().cpu().contiguous() for _, p in params])
        grad_norms.append(norm)
        for _, p in params:
            p.grad = None
    folds = []
    for f in (0, 1):
        held = fold_ids[1 - f]
        rows = [dict(index=i, question=panel[i]["qid"], tokens=len(panel[i]["answer"])) for i in held]
        diagnostics = {}
        for method in METHODS:
            diagnostics[method] = apply(params, initial, gradients[f], gradients[1 - f],
                                        group, states, step, method)
            with torch.no_grad():
                for i, row in zip(held, rows, strict=True):
                    data, seq, ref, ids, a = fixed[i]
                    row[method] = original.objective_sum(net, seq, data, ref, ids, a).item() - baseline[i]
            print(f"{arm}:{step} fold={f} {method} complete", flush=True)
        prior = old["folds"][f]
        # Historical two-arm replay is the positive reproducibility control.
        prior_rows = {r["question"]: r for r in prior["rows"]}
        errors = {}
        for method, historical in (("adam", "adam"), ("momentum", "graft")):
            errors[method] = max(abs(r[method] - prior_rows[r["question"]][historical]) /
                                 r["tokens"] for r in rows)
            assert errors[method] <= 2e-5, ("Historical per-token gain mismatch", errors)
        reference_radius = diagnostics["adam"]["adaptive_radius"]
        max_radius_gap = max(abs(d["adaptive_radius"] / reference_radius - 1)
                             for d in diagnostics.values())
        assert max_radius_gap < 2e-6
        max_move_gap = max(abs(d["move"] / diagnostics["adam"]["move"] - 1)
                           for d in diagnostics.values())
        folds.append(dict(source_fold=f, source_questions=[panel[i]["qid"] for i in fold_ids[f]],
                          source_grad_norm=grad_norms[f], rows=rows, diagnostics=diagnostics,
                          historical_control_max_per_token_error=errors,
                          max_adaptive_radius_gap=max_radius_gap,
                          max_actual_displacement_gap=max_move_gap))
    combined = aggregate(folds)
    if step == 0:
        # Zero history cannot test momentum. Equality of paired arms is a
        # numerical sanity check, with FP32 rounding allowed.
        for f in folds:
            for a, b in (("sgd", "momentum"), ("precond_grad", "adam")):
                assert max(abs(r[a]-r[b])/r["tokens"] for r in f["rows"]) <= 2e-5
    data = dict(anchor=arm, checkpoint=step, hypothetical_update=step+1,
                panel_sha256=panel_sha, group=dict(lr=group["lr"], betas=list(group["betas"]),
                eps=group["eps"], weight_decay=group["weight_decay"]),
                folds=folds, combined=combined, peak_bytes=torch.cuda.max_memory_allocated())
    out.mkdir(parents=True, exist_ok=True)
    original.atomic(out / f"{arm}-{step}.json", data,
                    lambda x, path: path.write_text(json.dumps(x, indent=2, allow_nan=False)+"\n"))
    print(json.dumps(combined, indent=2), flush=True)


def self_test():
    group = dict(betas=(0.9, 0.999), eps=1e-8, lr=1e-6, weight_decay=.01)
    g = torch.tensor([.03, -.12, .004, .7, -.009], dtype=torch.float32)
    old_m = torch.tensor([-.07, .09, .08, -.04, .02], dtype=torch.float32)
    old_v = torch.tensor([.002, .1, .0003, .3, .0008], dtype=torch.float32)
    for step in (0, 10, 25):
        m0 = old_m if step else torch.zeros_like(g)
        v0 = old_v if step else torch.zeros_like(g)
        m = .9*m0 + .1*g
        v = .999*v0 + .001*g.square()
        den = (v/(1-.999**(step+1))).sqrt()+1e-8
        a = (m/(1-.9**(step+1)))/den
        raw = dict(sgd=g, momentum=m, precond_grad=g/den, adam=a)
        got = {}
        for method in METHODS:
            d, target, *_ = direction(g, m0.clone(), v0.clone(), group, step, method)
            expected = raw[method]*(a.double().norm()/raw[method].double().norm()).float()
            torch.testing.assert_close(d, expected, rtol=2e-6, atol=2e-7)
            torch.testing.assert_close(d.double().norm(), target, rtol=2e-6, atol=1e-12)
            got[method] = d
        if step == 0:
            torch.testing.assert_close(got["sgd"], got["momentum"])
            torch.testing.assert_close(got["precond_grad"], got["adam"])
    zero = torch.zeros_like(g)
    for method in METHODS:
        d, radius, *_ = direction(zero, zero.clone(), zero.clone(), group, 0, method)
        assert not d.count_nonzero().item() and radius.item() == 0
    # Nonzero historical moment with zero current gradient must fail closed.
    try:
        direction(zero, old_m.clone(), old_v.clone(), group, 10, "sgd")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Missing zero-direction guard")
    rows = [dict(tokens=2, sgd=2., momentum=4., precond_grad=1., adam=3.) for _ in range(16)]
    result = aggregate([dict(rows=rows), dict(rows=rows)])
    assert result["gains"] == dict(sgd=1., momentum=2., precond_grad=.5, adam=1.5)
    assert result["contrasts"]["momentum_without_preconditioning"]["delta"] == 1.
    assert result["contrasts"]["interaction"]["delta"] == 0.
    print("PASS: direction formulas, norms, Base equivalence, zero guard, paired contrasts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?")
    parser.add_argument("--anchor", choices=("base", "adam", "graft"))
    parser.add_argument("--checkpoint", type=int, choices=(0, 10, 25))
    parser.add_argument("--output", type=Path, default=ROOT / "factorial-results")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.run_dir is None or (args.anchor, args.checkpoint) not in ANCHORS:
        parser.error("Use RUN_DIR --anchor base --checkpoint 0 or adam|graft --checkpoint 10|25")
    run(args.run_dir, args.anchor, args.checkpoint, args.output)


if __name__ == "__main__":
    main()

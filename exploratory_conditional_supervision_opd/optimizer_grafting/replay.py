import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.func import functional_call

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SD = EXP / "residual_recovery/shared_direction"
sys.path[:0] = [str(SD), str(EXP / "residual_recovery/c_training_sources")]
from packets import prepare, shards, STORE
import engine
import data


def block(parts, k, p):
    g = torch.empty_like(p)
    offset = 0
    for shape, start, v in sorted(parts[k], key=lambda el: el[1]):
        assert start == offset and tuple(p.shape) == shape
        g.view(-1)[start : start + v.numel()].copy_(v)
        offset += v.numel()
    assert offset == p.numel()
    return g


@torch.no_grad()
def step(p, g, clip):
    gc = g * clip
    u = gc / (gc.abs() + 1e-8)
    if gc.count_nonzero():
        graft = gc * (u.norm(dtype=torch.float64) / gc.norm(dtype=torch.float64)).to(gc)
    else:
        graft = gc
    mismatch = float(
        abs(graft.norm(dtype=torch.float64) - u.norm(dtype=torch.float64))
        / max(1.0, u.norm(dtype=torch.float64).item())
    )
    # Apply actual FP32 assignment; verify this implementation against torch AdamW.
    decay = p * (1.0 - 1e-6 * 0.01)
    return decay.add(u, alpha=1e-6), decay.add(graft, alpha=1e-6), mismatch


def params_and_geometry(weights, label, other):
    gparts, yparts = shards(label), shards(other)
    assert set(gparts) == set(yparts) == set(weights)
    norm = (
        sum(
            v.double().square().sum().item()
            for part in gparts.values()
            for _, _, v in part
        )
        ** 0.5
    )
    source = "extra_native.jsonl" if label.startswith("C") else "native.jsonl"
    native = next(
        r["norm"]
        for r in map(json.loads, (STORE / source).read_text().splitlines())
        if r["label"] == label
    )
    assert abs(norm / native - 1) < 1e-5
    clip = min(1.0, 1 / (norm + 1e-6))
    params = [{}, {}]
    geo = np.zeros((2, 2))
    maxerr = 0
    for key, p in weights.items():
        g = block(gparts, key, p)
        y = block(yparts, key, p)
        adam, graft, err = step(p, g, clip)
        maxerr = max(err, maxerr)
        for j, new in enumerate((adam, graft)):
            params[j][key] = new
            for x, a, b in zip(
                new.flatten().split(1048576),
                p.flatten().split(1048576),
                y.flatten().split(1048576),
            ):
                delta = (x - a).double()
                geo[j] += [delta.square().sum().item(), (delta * b).sum().item()]
        del g, y
    assert maxerr < 2e-6
    return params, dict(
        source_norm=norm,
        clip=clip,
        max_block_relative_error=maxerr,
        actual_move=geo[:, 0].__pow__(0.5).tolist(),
        dot=geo[:, 1].tolist(),
        dot_per_unit=(geo[:, 1] / np.sqrt(geo[:, 0])).tolist(),
    )


def hidden(model, par, tokens, rows):
    x = {"tok": torch.as_tensor(tokens)}
    args = engine.kw(x, int(max(rows)) + 1)
    body = {k[6:]: v for k, v in par.items() if k.startswith("model.")}
    return functional_call(model.model, body, (), args)[0][
        0, torch.as_tensor(rows, device="cuda")
    ]


def lp(model, par, x):
    h = hidden(model, par, x["tok"], x["pred"])
    return torch.cat(
        [
            (hs @ par["lm_head.weight"].T).log_softmax(1).gather(1, ids.cuda().long())
            for hs, ids in zip(h.split(48), x["ids"].split(48))
        ]
    )


def objective(shift, a):
    ratio = shift.clamp(-20, 20).exp()
    obj = torch.minimum(a * ratio, a * ratio.clamp(0.8, 1.2))
    return torch.where(a < 0, torch.maximum(3 * a, obj), obj)


@torch.no_grad()
def run(label):
    start = time.monotonic()
    fold = int(label[1])
    model = engine.setup()
    weights = dict(model.named_parameters())
    params, stats = params_and_geometry(weights, label, "A" + str(1 - fold))
    print("geometry", label, stats, flush=True)
    cap = data.load()
    split = json.loads(
        (EXP / "functional_only/cross_prompt_gradient/results.json").read_text()
    )["split"]
    questions = []
    obj = []
    native_gap = []
    for x, s in zip(cap, split, strict=True):
        if s["fold"] == fold:
            continue
        assert s["hash"] == x["prompt"]
        old = lp(model, weights, x)
        a = x["a"].cuda().double()
        native_gap.append(float((x["lp"].cuda() - old).abs().mean()))
        obj.append(
            [
                float(
                    (objective((lp(model, p, x) - old).double(), a) - a).sum()
                    * x["coeff"]
                )
                for p in params
            ]
        )
        questions.append(x["q"])
    packets, state = prepare()
    responses = np.full((2, len(state), 16), np.nan)
    for kind, ix, tok, rows, ids, base in packets:
        if kind != "pairs":
            continue

        def z(par):
            h = hidden(model, par, tok, rows)
            w = par["lm_head.weight"]
            return (
                torch.cat(
                    [
                        (w[j.long()] * v[:, None]).sum(-1)
                        for j, v in zip(
                            torch.as_tensor(ids, device="cuda").split(32), h.split(32)
                        )
                    ]
                )
                .cpu()
                .numpy()
            )

        old = z(weights)
        gap = old - base
        assert np.max(abs(gap - gap.mean(1, keepdims=True))) < 0.01
        for j, p in enumerate(params):
            responses[j, ix] = z(p).astype(float) - old
    assert np.isfinite(responses).all() and len(obj) == 32
    stats.update(
        seconds=time.monotonic() - start,
        peak_bytes=torch.cuda.max_memory_allocated(),
        mean_native_vs_fp32_old_logp_gap=float(np.mean(native_gap)),
    )
    np.savez_compressed(
        HERE / f"{label}.npz",
        state=state,
        response=responses,
        questions=questions,
        objective=obj,
    )
    (HERE / f"{label}.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    run(sys.argv[1])

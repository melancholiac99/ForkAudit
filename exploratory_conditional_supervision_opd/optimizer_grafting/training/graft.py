import hashlib
import json
import os
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
from safetensors import safe_open
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from archive_io import put, get

ROOT = Path(os.environ["GRAFT_RUN"])
STUDENT = Path(
    "/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd/student/model.safetensors"
)
MARKS = {1, 5, 10, 25, 50}
CHUNK = 1 << 20


def layout(actor, group):
    groups = []
    seen = set()
    for prefix, mod in actor.actor_module.named_modules():
        if not isinstance(mod, FSDP) or mod._handle is None:
            continue
        fp = mod._handle.flat_param
        assert id(fp) in {id(p) for p in group["params"]}
        for name, shape, info in zip(
            fp._fqns, fp._shapes, fp._shard_param_infos, strict=True
        ):
            key = ".".join(
                s
                for s in (prefix + "." + name).split(".")
                if s
                and s
                not in (
                    "_fsdp_wrapped_module",
                    "_checkpoint_wrapped_module",
                    "_orig_mod",
                )
            )
            assert key not in seen
            seen.add(key)
            groups.append((key, list(shape), fp, info))
    assert {id(p) for p in group["params"]} == {id(row[2]) for row in groups}
    return groups


def asbits(x):
    return x.detach().contiguous().cpu().numpy().view(np.uint32)


def vector(p, info):
    return p.view(-1).narrow(0, info.offset_in_shard, info.numel_in_shard)


@torch.no_grad()
def optimizer_step(actor):
    opt = actor.actor_optimizer
    assert len(opt.param_groups) == 1 and isinstance(opt, torch.optim.AdamW)
    group = opt.param_groups[0]
    lr = float(group["lr"])
    wd = float(group["weight_decay"])
    beta1, beta2 = group["betas"]
    assert not group.get("amsgrad", False) and not group.get("maximize", False)
    rows = layout(actor, group)
    old = {id(p): p.detach().cpu().clone() for p in group["params"]}
    opt.step()
    steps = {int(opt.state[p]["step"]) for p in group["params"]}
    assert len(steps) == 1
    step = steps.pop()
    bc1, bc2 = 1 - beta1**step, 1 - beta2**step
    device = group["params"][0].device
    norms = torch.zeros((len(rows), 2), device=device, dtype=torch.float64)
    for k, (_, _, p, info) in enumerate(rows):
        if not info.in_shard:
            continue
        state = opt.state[p]
        m, v = vector(state["exp_avg"], info), vector(state["exp_avg_sq"], info)
        for a, b in zip(m.split(CHUNK), v.split(CHUNK)):
            den = b.sqrt().div_(bc2**0.5).add_(group["eps"])
            norms[k, 0] += (a / bc1 / den).norm(dtype=torch.float64).square()
            norms[k, 1] += a.norm(dtype=torch.float64).square()
    dist.all_reduce(norms)
    scales = torch.where(
        norms[:, 1] > 0, (norms[:, 0] / norms[:, 1]).sqrt(), 0
    ).tolist()
    mark = step in MARKS
    rank = dist.get_rank()
    path = ROOT / "snapshots" / str(step)
    if mark:
        path.mkdir(parents=True, exist_ok=True)
        f = (path / f"{rank}.partial").open("wb")
    manifest = []
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    with safe_open(str(STUDENT), framework="pt", device="cpu") as initial:
        for k, (name, shape, p, info) in enumerate(rows):
            if not info.in_shard:
                continue
            scale = scales[k]
            state = opt.state[p]
            m, v = vector(state["exp_avg"], info), vector(state["exp_avg_sq"], info)
            prior = vector(old[id(p)], info)
            params = vector(p, info)
            if mark:
                ref = initial.get_tensor(name).reshape(-1)
                assert list(initial.get_slice(name).get_shape()) == shape
                begin = info.intra_param_start_idx
                digests = [hashlib.sha256() for _ in range(5)]
                offset = f.tell()
            for j, (a, b, old_cpu, new) in enumerate(
                zip(
                    m.split(CHUNK),
                    v.split(CHUNK),
                    prior.split(CHUNK),
                    params.split(CHUNK),
                )
            ):
                before = old_cpu.to(device)
                adaptive = before.mul(1 - lr * wd)
                adam = new.clone() if mark else None
                new.copy_(adaptive).add_(a, alpha=-lr * scale)
                delta = (new - before).double()
                sums[0] += delta.square().sum()
                if mark:
                    d = (adam - before).double()
                    sums[1] += d.square().sum()
                    sums[2] += (d * delta).sum()
                    den = b.sqrt().div_(bc2**0.5).add_(group["eps"])
                    estimate = adaptive.addcdiv_(a, den, value=-lr / bc1)
                    reverse = new.add(a, alpha=lr * scale).div_(1 - lr * wd)
                    base = (
                        ref[begin + j * CHUNK : begin + j * CHUNK + len(a)]
                        .float()
                        .numpy()
                        .view(np.uint32)
                    )
                    fields = [asbits(t) for t in (new, before, adam, a, b)]
                    for h, x in zip(digests, fields):
                        h.update(x)
                    for x in (
                        fields[0] ^ base,
                        fields[1] ^ asbits(reverse),
                        fields[2] ^ asbits(estimate),
                        fields[3],
                        fields[4],
                    ):
                        put(f, x)
                    sums[3] += a.norm(dtype=torch.float64).square() * scale**2
            if mark:
                manifest.append(
                    dict(
                        name=name,
                        shape=shape,
                        start=begin,
                        n=len(m),
                        offset=offset,
                        scale=scale,
                        sha=[h.hexdigest() for h in digests],
                    )
                )
    dist.all_reduce(sums)
    actor.selfrl_move = float(sums[0].sqrt())
    if mark:
        f.close()
        (path / f"{rank}.partial").replace(path / f"{rank}.bin")
        receipt = dict(
            step=step,
            rank=rank,
            lr=lr,
            wd=wd,
            eps=group["eps"],
            betas=list(group["betas"]),
            entries=manifest,
            motion=sums.tolist(),
            adaptive_relative_norm_error=abs(
                float(sums[3] / norms[:, 0].sum()) ** 0.5 - 1
            ),
        )
        receipt["group_options"] = {k: OmegaConf.to_container(v, resolve=True) if OmegaConf.is_config(v) else v for k, v in group.items() if k != "params"}
        assert receipt["adaptive_relative_norm_error"] < 1e-6
        (path / f"{rank}.json").write_text(json.dumps(receipt) + "\n")

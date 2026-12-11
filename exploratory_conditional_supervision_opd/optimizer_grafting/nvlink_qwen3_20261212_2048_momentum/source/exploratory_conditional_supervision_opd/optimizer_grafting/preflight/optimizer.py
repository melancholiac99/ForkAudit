"""First-generation tensorwise grafting on the native FSDP AdamW update."""
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

CHUNK = 1 << 20


def logical_name(*parts):
    wrappers = {"_fsdp_wrapped_module", "_checkpoint_wrapped_module", "_orig_mod"}
    return ".".join(x for part in parts for x in part.split(".") if x and x not in wrappers)


def layout(module, params):
    rows, aliases = [], {}
    for prefix, sub in module.named_modules():
        if not isinstance(sub, FSDP) or sub._handle is None:
            continue
        p = sub._handle.flat_param
        for name, shape, shard in zip(p._fqns, p._shapes, p._shard_param_infos, strict=True):
            rows.append((logical_name(prefix, name), p, shard, shape.numel()))
        for info in p._shared_param_infos:
            alias = logical_name(prefix, info.module_name, info.param_name)
            owner = logical_name(prefix, info.prim_module_name, info.prim_param_name)
            aliases[alias] = owner
    names = {r[0] for r in rows}
    if len(names) != len(rows) or {id(p) for _, p, _, _ in rows} != {id(p) for p in params}:
        raise RuntimeError("FSDP logical parameter partition does not match the optimizer")
    owner = aliases.get("lm_head.weight", "lm_head.weight")
    embedding = aliases.get("model.embed_tokens.weight", "model.embed_tokens.weight")
    if owner != embedding or owner not in names:
        raise RuntimeError(f"Expected exactly one logical shared embedding/head block: {aliases}")
    return rows, aliases


def flat_view(tensor, shard):
    return tensor.view(-1).narrow(0, shard.offset_in_shard, shard.numel_in_shard)


@torch.no_grad()
def step(actor):
    opt = actor.actor_optimizer
    group, = opt.param_groups
    if not isinstance(opt, torch.optim.AdamW) or group["amsgrad"] or group["maximize"]:
        raise TypeError("Expected native AdamW moments")
    params = group["params"]
    rows, aliases = layout(actor.actor_module, params)
    if any(p.dtype != torch.float32 for p in params):
        raise ValueError("Expected FP32 optimizer parameters")
    old = {id(p): p.detach().cpu().clone() for p in params}
    opt.step()
    steps = {int(opt.state[p]["step"]) for p in params}
    step_id, = steps
    beta1, beta2 = group["betas"]
    bc1, bc2_sqrt = 1 - beta1 ** step_id, (1 - beta2 ** step_id) ** 0.5
    device = params[0].device
    norms = torch.zeros((len(rows), 3), device=device, dtype=torch.float64)
    for i, (_, p, shard, _) in enumerate(rows):
        if not shard.in_shard:
            continue
        state = opt.state[p]
        moment = flat_view(state["exp_avg"], shard)
        square = flat_view(state["exp_avg_sq"], shard)
        norms[i, 2] = moment.numel()
        for m, v in zip(moment.split(CHUNK), square.split(CHUNK), strict=True):
            adam = (m / bc1) / (v.sqrt() / bc2_sqrt + group["eps"])
            norms[i, 0] += adam.double().square().sum()
            norms[i, 1] += m.double().square().sum()
    dist.all_reduce(norms)
    counts = [n for _, _, _, n in rows]
    if norms[:, 2].tolist() != counts:
        raise RuntimeError("The FSDP shards do not cover each logical parameter exactly once")
    lr, decay = group["lr"], 1 - group["lr"] * group["weight_decay"]
    graft = os.environ["OPD_OPTIMIZER_ARM"] == "graft"
    scales = torch.where(norms[:, 1] > 0, (norms[:, 0] / norms[:, 1]).sqrt(), 0).tolist()
    applied = torch.zeros(len(rows), device=device, dtype=torch.float64)
    move = torch.zeros((), device=device, dtype=torch.float64)
    for i, (_, p, shard, _) in enumerate(rows):
        if not shard.in_shard:
            continue
        original = flat_view(old[id(p)], shard)
        current = flat_view(p, shard)
        moment = flat_view(opt.state[p]["exp_avg"], shard)
        for before_cpu, now, m in zip(original.split(CHUNK), current.split(CHUNK),
                                      moment.split(CHUNK), strict=True):
            before = before_cpu.to(device)
            if graft:
                applied[i] += (m * scales[i]).double().square().sum()
                now.copy_(before).mul_(decay).add_(m, alpha=-lr * scales[i])
            move += (now - before).double().square().sum()
    dist.all_reduce(move)
    if graft:
        dist.all_reduce(applied)
        expected = norms[:, 0].sqrt()
        error = torch.where(expected > 0, (applied.sqrt() - expected).abs() / expected, applied.sqrt())
        mismatch = error.max().item()
        if mismatch >= 2e-6:
            raise RuntimeError(f"Per-tensor adaptive norm mismatch: {mismatch}")
    else:
        mismatch = None
    if dist.get_rank() == 0:
        receipt = dict(step=step_id, arm=os.environ["OPD_OPTIMIZER_ARM"], logical_tensors=len(rows),
                       aliases=aliases, max_tensor_relative_norm_error=mismatch,
                       update_norm=move.sqrt().item(), lr=lr)
        with (Path(os.environ["OPD_OPTIMIZER_RUN"]) / "optimizer.jsonl").open("a") as out:
            out.write(json.dumps(receipt, allow_nan=False) + "\n")

"""R1 fixed-gain Momentum step with Qwen3 first-step calibration and FSDP accounting."""

import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

from qwen_grafting_optimizer import CHUNK, flat_view, layout

ALPHA_KEY = "opd_fixed_momentum_alpha"


def calibrate(rows, group, device):
    """At t=1, bias-corrected Adam's denominator is |g| + eps."""
    squares = torch.zeros(2, dtype=torch.float64, device=device)
    for _, p, shard, _ in rows:
        if not shard.in_shard:
            continue
        for grad in flat_view(p.grad, shard).split(CHUNK):
            adam = grad / (grad.abs() + group["eps"])
            squares[0] += grad.double().square().sum()
            squares[1] += adam.double().square().sum()
    dist.all_reduce(squares)
    grad_norm, adam_norm = squares.sqrt().tolist()
    target = group["lr"] * adam_norm
    if not (math.isfinite(grad_norm) and math.isfinite(target) and grad_norm > 0 and target > 0):
        raise FloatingPointError("Nonfinite or zero first-step calibration")
    return target / grad_norm, grad_norm, target


@torch.no_grad()
def step(actor):
    opt = actor.actor_optimizer
    group, = opt.param_groups
    beta = group["betas"][0]
    if beta != 0.9:
        raise ValueError(f"Expected the original beta1 of 0.9, got {beta}")
    params = group["params"]
    rows, aliases = layout(actor.actor_module, params)
    if len(rows) != 310 or any(p.dtype != torch.float32 or p.grad is None for p in params):
        raise ValueError("Expected FP32 gradients and 310 logical Qwen3 tensors")
    device = params[0].device
    prior_steps = {int(opt.state[p].get("step", 0)) for p in params}
    previous_step, = prior_steps
    calibration = {}
    if previous_step == 0:
        if ALPHA_KEY in group:
            raise ValueError("Unexpected alpha before the first optimizer step")
        alpha, grad_norm, target = calibrate(rows, group, device)
        group[ALPHA_KEY] = alpha
        calibration = {"first_clipped_grad_norm": grad_norm, "first_adam_adaptive_norm": target}
    gain = group[ALPHA_KEY]
    if not (math.isfinite(gain) and gain > 0):
        raise FloatingPointError("Invalid fixed momentum alpha")

    step_id = previous_step + 1
    for p in params:
        state = opt.state[p]
        if not state:
            state.update(step=0, exp_avg=torch.zeros_like(p))
        if set(state) != {"step", "exp_avg"} or state["exp_avg"].dtype != torch.float32:
            raise ValueError("Expected only the FP32 first-moment tensor and the step index")
        state["step"] = step_id
        state["exp_avg"].lerp_(p.grad, 1 - beta)

    decay = 1 - group["lr"] * group["weight_decay"]
    coefficient = gain / (1 - beta ** step_id)
    move_squared = torch.zeros((), dtype=torch.float64, device=device)
    coverage = 0
    for _, p, shard, _ in rows:
        if not shard.in_shard:
            continue
        weights = flat_view(p, shard)
        momentum = flat_view(opt.state[p]["exp_avg"], shard)
        coverage += weights.numel()
        for weight, moment in zip(weights.split(CHUNK), momentum.split(CHUNK), strict=True):
            old = weight.clone()
            weight.mul_(decay).add_(moment, alpha=-coefficient)
            move_squared += (weight.double() - old).square().sum()
    measured = torch.stack((move_squared, move_squared.new_tensor(coverage)))
    dist.all_reduce(measured)
    move_squared, count = measured.tolist()
    if count != sum(size for _, _, _, size in rows):
        raise RuntimeError("Incomplete or duplicate logical FSDP shard coverage")
    if not (math.isfinite(move_squared) and move_squared > 0):
        raise FloatingPointError("Unexpected nonfinite or zero parameter movement")
    move = math.sqrt(move_squared)
    if step_id == 1 and not math.isclose(move, calibration["first_adam_adaptive_norm"], rel_tol=0.002):
        raise RuntimeError("The realized first-step movement failed to match the Adam adaptive norm")
    actor.selfrl_move = move
    if dist.get_rank() == 0:
        receipt = dict(step=step_id, arm="momentum", logical_tensors=len(rows), aliases=aliases,
                       update_norm=move, lr=group["lr"], alpha=gain, beta=beta,
                       weight_decay=group["weight_decay"], **calibration)
        with (Path(os.environ["OPD_OPTIMIZER_RUN"]) / "optimizer.jsonl").open("a") as stream:
            stream.write(json.dumps(receipt, allow_nan=False) + "\n")

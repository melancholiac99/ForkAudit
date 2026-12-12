"""FP32 momentum determines the step length, while the clipped gradient sets the direction."""

import math
import os

import torch
import torch.distributed as dist


@torch.no_grad()
def optimizer_step(actor):
    optimizer = actor.actor_optimizer
    group, = optimizer.param_groups
    params = group["params"]
    beta = group["betas"][0]
    gain = float(os.environ["OPD_FIXED_MOMENTUM_LR"])
    decay = 1 - group["lr"] * group["weight_decay"]
    norms = torch.zeros(3, dtype=torch.float64, device=params[0].device)
    step = None
    for parameter in params:
        grad = parameter.grad
        assert parameter.dtype == grad.dtype == torch.float32
        state = optimizer.state[parameter]
        if not state:
            state.update(step=0, exp_avg=torch.zeros_like(parameter))
        assert set(state) == {"step", "exp_avg"}
        state["step"] = int(state["step"]) + 1
        step = state["step"] if step is None else step
        assert state["step"] == step
        moment = state["exp_avg"]
        for g, m in zip(grad.flatten().split(1 << 20), moment.flatten().split(1 << 20), strict=True):
            norms[0] += g.double().square().sum()
            norms[1] += m.double().square().sum()
            m.lerp_(g, 1 - beta)
            norms[2] += m.double().square().sum()
    dist.all_reduce(norms)
    g_norm, old_norm, m_norm = norms.sqrt().tolist()
    assert all(math.isfinite(x) for x in (g_norm, old_norm, m_norm))
    native_scale = gain / (1 - beta**step)
    radius = native_scale * m_norm if g_norm else 0.0
    scale = radius / g_norm if g_norm else 0.0
    lengths = torch.zeros(3, dtype=torch.float64, device=norms.device)
    for parameter in params:
        moment = optimizer.state[parameter]["exp_avg"]
        for weight, grad, m in zip(
            parameter.flatten().split(1 << 20), parameter.grad.flatten().split(1 << 20),
            moment.flatten().split(1 << 20), strict=True,
        ):
            old = weight.clone()
            weight.mul_(decay)
            if g_norm:
                if step == 1:
                    # Equal mathematical directions. Use native arithmetic at the shared first step.
                    weight.add_(m, alpha=-native_scale)
                    lengths[1] += (m.double() * native_scale).square().sum()
                    lengths[2] = torch.maximum(lengths[2], (weight - old.mul(decay).add_(m, alpha=-native_scale)).abs().max().double())
                else:
                    weight.add_(grad, alpha=-scale)
                    lengths[1] += (grad.double() * scale).square().sum()
            lengths[0] += (weight.double() - old).square().sum()
    dist.all_reduce(lengths)
    actual, adaptive = lengths[:2].sqrt().tolist()
    first_step_error = lengths[2].item()
    assert first_step_error == 0
    assert math.isclose(adaptive, radius, rel_tol=1e-10, abs_tol=1e-12)
    actor.selfrl_move = actual
    actor.direction_metrics = {
        "optimizer/clipped_gradient_norm": g_norm,
        "optimizer/prior_momentum_norm": old_norm,
        "optimizer/momentum_norm": m_norm,
        "optimizer/target_update_l2": radius,
        "optimizer/adaptive_update_l2": adaptive,
        "optimizer/first_step_native_error": first_step_error,
        "optimizer/state_step": step,
    }

"""Check the global norm, native first step and zero-gradient behavior on two CPU ranks."""

import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from optimizer import optimizer_step


def check_rank(rank, url):
    dist.init_process_group("gloo", init_method=url, world_size=2, rank=rank)
    gain = 0.03580536326799765
    os.environ["OPD_FIXED_MOMENTUM_LR"] = str(gain)
    p = torch.nn.Parameter(torch.tensor([2.0, -3.0]) * (rank + 1))
    optimizer = torch.optim.AdamW([p], lr=0.01, weight_decay=0.5, betas=(0.9, 0.999))
    actor = SimpleNamespace(actor_optimizer=optimizer)
    old = p.detach().clone()
    p.grad = torch.tensor([1.0, 2.0]) * (rank + 1)
    first = torch.zeros_like(p).lerp(p.grad, 0.1)
    expected = old.mul(0.995).add_(first, alpha=-gain / (1 - 0.9))
    optimizer_step(actor)
    torch.testing.assert_close(p, expected, atol=0, rtol=0)
    assert math.isclose(actor.direction_metrics["optimizer/clipped_gradient_norm"], 5)
    assert actor.direction_metrics["optimizer/first_step_native_error"] == 0

    old = p.detach().clone()
    p.grad = torch.tensor([-2.0, 1.0]) * (rank + 1)
    new = first.lerp(p.grad, 0.1)
    radius = gain * new.double().norm().item() * math.sqrt(5) / (rank + 1) / (1 - 0.9**2)
    expected = old.mul(0.995).add_(p.grad, alpha=-radius / 5)
    optimizer_step(actor)
    torch.testing.assert_close(p, expected, atol=1e-7, rtol=0)
    assert math.isclose(actor.direction_metrics["optimizer/adaptive_update_l2"], radius, rel_tol=1e-6)

    old = p.detach().clone()
    p.grad.zero_()
    optimizer_step(actor)
    torch.testing.assert_close(p, old.mul(0.995), atol=0, rtol=0)
    assert actor.direction_metrics["optimizer/momentum_norm"] > 0
    assert actor.direction_metrics["optimizer/adaptive_update_l2"] == 0
    assert set(optimizer.state[p]) == {"step", "exp_avg"}
    dist.destroy_process_group()


class OptimizerTest(unittest.TestCase):
    def test_global_step(self):
        with tempfile.TemporaryDirectory() as folder:
            mp.spawn(check_rank, args=((Path(folder) / "dist").as_uri(),), nprocs=2)


if __name__ == "__main__":
    unittest.main()

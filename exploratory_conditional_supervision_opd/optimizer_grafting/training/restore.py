"""Restore three counterfactual parameter states and Adam moments, validating all bytes."""

import json
import hashlib
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch
from archive_io import get
from train import ROOT, HERE

BASE = Path("/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd/student")
CHUNK = 1 << 20


@torch.no_grad()
def restore(path, which, model=None):
    receipts = [json.loads((path / f"{rank}.json").read_text()) for rank in range(4)]
    names = {}
    tested = False
    with safe_open(
        str(BASE / "model.safetensors"), framework="pt", device="cpu"
    ) as base:
        for rank, r in enumerate(receipts):
            assert (
                r["step"] == int(path.name)
                and rank == r["rank"]
                and r["adaptive_relative_norm_error"] < 1e-6
            )
            lr, wd, b1, b2, eps = r["lr"], r["wd"], *r["betas"], r["eps"]
            with (path / f"{rank}.bin").open("rb") as f:
                for ent in r["entries"]:
                    name = ent["name"]
                    start = ent["start"]
                    n = ent["n"]
                    names.setdefault(name, []).append((start, n))
                    assert f.tell() == ent["offset"]
                    basep = base.get_tensor(name).flatten()
                    hs = [hashlib.sha256() for _ in range(5)]
                    for j in range(0, n, CHUNK):
                        size = min(n - j, CHUNK)
                        local = (
                            basep[start + j : start + j + size]
                            .float()
                            .numpy()
                            .view(np.uint32)
                        )
                        z, oldbits, adambits, m, v = [get(f) for _ in range(5)]

                        def tensor(bits):
                            return torch.from_numpy(bits.view(np.float32)).cuda()

                        post = tensor(z ^ local)
                        m = tensor(m)
                        v = tensor(v)
                        reverse = post.add(m, alpha=lr * ent["scale"]).div_(
                            1.0 - lr * wd
                        )
                        old = tensor(reverse.cpu().numpy().view(np.uint32) ^ oldbits)
                        den = v.sqrt().div_((1 - b2 ** r["step"]) ** 0.5).add_(eps)
                        candidate = old.mul(1 - lr * wd).addcdiv_(
                            m, den, value=-lr / (1 - b1 ** r["step"])
                        )
                        adam = tensor(
                            candidate.cpu().numpy().view(np.uint32) ^ adambits
                        )
                        arrays = (post, old, adam, m, v)
                        for h, a in zip(hs, arrays):
                            h.update(a.cpu().numpy())
                        if not tested:
                            # Round-trip a live PyTorch AdamW state, then check its next update.
                            p = post[:128].clone()
                            o = torch.optim.AdamW(
                                [p],
                                lr=lr,
                                betas=(b1, b2),
                                eps=eps,
                                weight_decay=wd,
                                foreach=False,
                            )
                            state = o.state_dict()
                            state["state"][0] = dict(
                                step=torch.tensor(float(r["step"])),
                                exp_avg=m[: len(p)].clone(),
                                exp_avg_sq=v[: len(p)].clone(),
                            )
                            o.load_state_dict(state)
                            assert torch.equal(
                                o.state[p]["exp_avg"], m[: len(p)]
                            ) and torch.equal(o.state[p]["exp_avg_sq"], v[: len(p)])
                            g = torch.full_like(p, 0.001)
                            p.grad = g
                            m2 = m[: len(p)].lerp(g, 1 - b1)
                            v2 = v[: len(p)] * b2 + (1 - b2) * g.square()
                            expected = p.mul(1 - lr * wd).addcdiv_(
                                m2,
                                v2.sqrt()
                                .div_((1 - b2 ** (r["step"] + 1)) ** 0.5)
                                .add_(eps),
                                value=-lr / (1 - b1 ** (r["step"] + 1)),
                            )
                            o.step()
                            torch.testing.assert_close(
                                p, expected, atol=2e-8, rtol=1e-7
                            )
                            tested = True
                        if model is not None:
                            for i, net in enumerate(model):
                                net.get_parameter(name).view(-1)[
                                    start + j : start + j + size
                                ].copy_(arrays[i])
                    assert [h.hexdigest() for h in hs] == ent["sha"], (rank, name)
                assert not f.read(1)
        assert set(names) == set(base.keys())
        for name, parts in names.items():
            total = 0
            for s, n in sorted(parts):
                assert s == total
                total += n
            assert total == base.get_tensor(name).numel()
    return receipts[0]["motion"]


if __name__ == "__main__":
    d = Path(sys.argv[1])
    restore(d, 0)
    (d / "verified.json").write_text(
        json.dumps(
            {
                "step": int(d.name),
                "ranks": 4,
                "sha256_fields_per_slice": 5,
                "optimizer_roundtrip": True,
            }
        )
        + "\n"
    )

"""Finite-step held-out A ratio objective with current pre-step Top-16 support."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from restore import restore, BASE
from train import ROOT, HERE

sys.path.insert(0, str(HERE.parent))
from replay import objective


@torch.inference_mode()
def measure(step):
    src = BASE.parents[1] / "conditional-feedback/diagnostic.pt"
    assert (
        hashlib.sha256(src.read_bytes()).hexdigest()
        == "727d39ec99567a28fd58d2b75184de970beccdad657b3786ef68f3db9d3ff83a"
    )
    rows = torch.load(src, map_location="cpu")

    def model(path):
        return (
            AutoModelForCausalLM.from_pretrained(
                path, dtype=torch.float32, attn_implementation="sdpa"
            )
            .eval()
            .cuda()
        )

    torch.set_float32_matmul_precision("highest")
    teacher = model(BASE.parent / "teacher")
    nets = [model(BASE) for _ in range(3)]
    location = ROOT / "formal/snapshots" / str(step)
    motion = restore(location, 0, nets)
    graft, old, adam = nets
    vals = []
    stable = []
    for r in rows:
        seq = torch.tensor([r["prompt"] + r["answer"].tolist()], device="cuda")

        def logp(net):
            return (
                net(seq, use_cache=False, logits_to_keep=65)
                .logits[0, :-1]
                .float()
                .log_softmax(-1)
            )

        lp, ids = logp(old).topk(16)
        tq = logp(teacher).gather(1, ids)
        a = lp.double().softmax(-1) * (tq - lp).double()

        def change(net):
            shift = (logp(net).gather(1, ids) - lp).double()
            return float((objective(shift, a) - a).sum(-1).mean())

        vals.append([change(adam), change(graft)])
        stable.append(str(r["qid"]))
    v = np.array(vals)
    out = dict(
        step=step,
        questions=stable,
        adam_graft=v.tolist(),
        mean=v.mean(0).tolist(),
        difference=float((v[:, 1] - v[:, 0]).mean()),
        move_cosine=motion[2] / (motion[0] * motion[1]) ** 0.5,
        move_norms_adam_graft=[motion[1] ** 0.5, motion[0] ** 0.5],
        verified_all_snapshot_bytes=True,
    )
    target = ROOT / f"probe-{step}.json"
    target.with_suffix(".partial").write_text(json.dumps(out, indent=2) + "\n")
    target.with_suffix(".partial").replace(target)


if __name__ == "__main__":
    measure(int(sys.argv[1]))

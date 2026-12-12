"""Verify the three native checkpoints, then reuse the archived AIME evaluator."""

import argparse
import json
import sys

import torch

from train import HERE, ROOT

sys.path.insert(0, str(HERE.parent / "long_response/paired50"))
# The legacy evaluator imports its sibling training launcher by the same bare name.
current_train = sys.modules.pop("train")
try:
    from run import checkpoint, evaluate, records
finally:
    sys.modules["train"] = current_train


EVALUATION_ORDER = (25, 10, 50)


def verify_states(step):
    folder = ROOT / "checkpoints" / f"global_step_{step}" / "actor"
    assert checkpoint(ROOT, step, world=2)
    for rank in range(2):
        native = torch.load(folder / f"optim_world_size_2_rank_{rank}.pt", map_location="cpu", mmap=True, weights_only=False)
        group, = native["param_groups"]
        states = [native["state"][key] for key in group["params"]]
        assert group["betas"][0] == 0.9 and group["weight_decay"] == 0.01
        assert all(set(s) == {"exp_avg", "step"} and int(s["step"]) == step for s in states)
        assert all(s["exp_avg"].dtype == torch.float32 and torch.isfinite(s["exp_avg"]).all() for s in states)
        params = [torch.nn.Parameter(torch.empty_like(s["exp_avg"])) for s in states]
        optimizer = torch.optim.AdamW(params)
        optimizer.load_state_dict(native)
        for param, state in zip(params, states, strict=True):
            restored = optimizer.state[param]
            assert int(restored["step"]) == step and torch.equal(restored["exp_avg"], state["exp_avg"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=int, choices=EVALUATION_ORDER)
    options = parser.parse_args()
    torch.set_num_threads(4)
    completed = records(ROOT)
    if options.only is None:
        assert completed == list(range(1, 51))
    else:
        assert completed[:options.only] == list(range(1, options.only + 1))
    for step in (options.only,) if options.only is not None else EVALUATION_ORDER:
        receipt = ROOT / f"evaluated-{step}.json"
        if receipt.exists():
            continue
        verify_states(step)
        print(f"Step {step}: model, first moment and data cursor files verified", flush=True)
        evaluate(ROOT, step, gpus=(0, 1))
        temp = receipt.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(step=step, shards=8, world=2, optimizer_state=["step", "exp_avg"])))
        temp.replace(receipt)
        # The checkpoint is retained. This export can be reconstructed.
        for name in ("verified.json", "model.safetensors"):
            (ROOT / "export" / str(step) / name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()

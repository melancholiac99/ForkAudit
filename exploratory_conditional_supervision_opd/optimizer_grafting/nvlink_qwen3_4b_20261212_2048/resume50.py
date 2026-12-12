"""Resume the original Qwen3-4B training config from its step 25 checkpoint."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch
from verify_state import optimizer_receipts, verify_step

ROOT = Path(__file__).resolve().parent
ARMS = ("adam", "momentum", "graft")


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify_count(checkpoint, updates):
    state = torch.load(checkpoint / "data.pt", map_location="cpu", weights_only=False)
    sampler = state["_snapshot"]["_main_snapshot"]["_sampler_iter_state"]
    assert state["_steps_since_snapshot"] == 0
    assert sampler["samples_yielded"] == updates * 64
    return sampler["samples_yielded"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--configure-only", action="store_true")
    args = parser.parse_args()
    arm = args.arm
    source = ROOT / f"{arm}-formal"
    old = source / "checkpoints/global_step_25"
    out = ROOT / f"{arm}-continue50"
    start_path = out / "source_verified.json"
    alpha = optimizer_receipts(source, 25) if arm == "momentum" else None
    verified = {"rank_state": verify_step(old, 25, alpha), "samples": verify_count(old, 25), "alpha": alpha}
    original = json.loads((source / "argv.json").read_text())
    overrides = {
        "trainer.total_training_steps": "50",
        "trainer.resume_mode": "resume_path",
        "trainer.resume_from_path": str(old),
        "trainer.default_local_dir": str(out / "checkpoints"),
        "trainer.validation_data_dir": str(out / "validation"),
        "hydra.run.dir": str(out / "hydra"),
    }
    if (out / "completed.json").is_file():
        return
    if (out / "optimizer.jsonl").is_file():
        raise RuntimeError(f"Existing continuation log requires recovery from {out}")
    out.mkdir(exist_ok=True)
    if start_path.exists():
        assert json.loads(start_path.read_text()) == verified
    else:
        start_path.write_text(json.dumps(verified, indent=2)+"\n")
    if not args.configure_only:
        src_bytes = sum(x.stat().st_size for x in old.rglob("*") if x.is_file())
        if shutil.disk_usage(out).free < src_bytes + 4 * 2**30:
            raise RuntimeError(f"Insufficient space for the complete step 50 checkpoint of {arm}")
    ray = tempfile.mkdtemp(prefix="fa4b-resume-", dir="/tmp")
    overrides["+ray_kwargs.ray_init._temp_dir"] = ray
    options = []
    for option in original[2:]:
        key, sep, value = option.partition("=")
        assert sep
        options.append(f"{key}={overrides.pop(key,value)}")
    options += [f"{k}={v}" for k,v in overrides.items()]
    argv = [sys.executable, original[1], *options]
    (out / "argv.json").write_text(json.dumps(argv,indent=2)+"\n")
    include = Path(sys.executable).parent.parent / "python-dev/usr/include"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3", CUDA_HOME="/usr/local/cuda",
               HF_HOME="/root/data/forkaudit/huggingface", HF_HUB_OFFLINE="1", HYDRA_FULL_ERROR="1",
               PYTHONPATH=f"{source/'backend'}:{Path(original[1]).parent}",
               PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}",
               OPD_OPTIMIZER_ARM=arm, OPD_OPTIMIZER_RUN=str(out),
               VERL_FILE_LOGGER_PATH=str(out / "driver.jsonl"),
               TMPDIR=ray, XDG_CACHE_HOME=str(out / "cache"), WANDB_MODE="disabled",
               OMP_NUM_THREADS="2", CPATH=f"{include/'python3.12'}:{include}",
               VLLM_CACHE_ROOT=str(ROOT / "vllm-cache"))
    with (out / "resolved.yaml").open("w") as file:
        subprocess.run([*argv, "--cfg", "job", "--resolve"], env=dict(env, CUDA_VISIBLE_DEVICES=""),
                       stdout=file, check=True)
    if args.configure_only:
        return
    with (out / "launch.log").open("w") as file:
        subprocess.run(argv, cwd=Path(original[1]).parents[2], env=env,
                       stdout=file, stderr=subprocess.STDOUT, check=True)
    expected = list(range(26, 51))
    optimizer = read_lines(out / "optimizer.jsonl")
    driver = [r for r in read_lines(out / "driver.jsonl") if "actor/grad_norm" in r["data"]]
    assert [r["step"] for r in optimizer] == [r["step"] for r in driver] == expected
    assert all(math.isfinite(r["update_norm"]) and r["update_norm"] > 0 for r in optimizer)
    if alpha is not None:
        assert all(r["alpha"] == alpha and r["beta"] == .9 for r in optimizer)
    checkpoint = out / "checkpoints/global_step_50"
    result = dict(arm=arm, start=25, end=50, alpha=alpha,
                  ranks=verify_step(checkpoint, 50, alpha), samples=verify_count(checkpoint, 50))
    (out / "completed.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()

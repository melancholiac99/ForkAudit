import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/data4/ForkAudit/graft-A")
ORIGINAL = Path("/mnt/data3/ForkAudit/fork-branched-opd/short-prefix-opd/baseline-2048")


def train(stage):
    run = ROOT / stage
    run.mkdir(parents=True, exist_ok=True)
    vendor = run / "backend"
    if (run / "driver.jsonl").exists():
        raise RuntimeError(f"Existing step log in {run}")
    shutil.copytree(
        ORIGINAL / "backend",
        vendor,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    path = vendor / "verl/workers/actor/dp_actor.py"
    s = path.read_text()
    old = "from selfrl_diagnostics import optimizer_step"
    assert s.count(old) == 1
    path.write_text(s.replace(old, "from graft import optimizer_step"))
    for name in ("graft.py", "archive_io.py"):
        shutil.copyfile(HERE / name, vendor / name)
    short = Path("/tmp") / ("agraft-" + stage)
    if not short.exists():
        short.symlink_to(run)
    assert short.resolve() == run
    argv = [
        s.replace(str(ORIGINAL), str(run)).replace(
            "/run/short-opd-baseline-2048/", str(short) + "/"
        )
        for s in json.loads((ORIGINAL / "argv.json").read_text())
    ]
    steps = 1 if stage == "smoke" else 50
    options = {
        "trainer.total_training_steps": steps,
        "trainer.save_freq": -1 if stage == "smoke" else 50,
        "actor_rollout_ref.actor.checkpoint.save_contents": "[model]",
    }
    for k, v in options.items():
        match = [i for i, s in enumerate(argv) if s.split("=")[0] == k]
        if match:
            argv[match[0]] = f"{k}={v}"
        else:
            argv.append(f"{k}={v}")
    for name in ("tmp", "cache", "hf"):
        (run / name).mkdir(exist_ok=True)
    env = dict(
        os.environ,
        GRAFT_RUN=str(run),
        PYTHONPATH=str(vendor) + ":" + str(Path(argv[1]).parent),
        WANDB_MODE="disabled",
        HF_HUB_OFFLINE="1",
        VERL_FILE_LOGGER_PATH=str(run / "driver.jsonl"),
        TMPDIR=str(run / "tmp"),
        XDG_CACHE_HOME=str(run / "cache"),
        HF_HOME=str(run / "hf"),
        MPLCONFIGDIR=str(run / "cache/mpl"),
        OPD_MIN_FREE_GB="0.25",
    )
    (run / "argv.json").write_text(json.dumps(argv, indent=2) + "\n")
    with (run / "launch.log").open("a") as f:
        subprocess.run(
            argv,
            env=env,
            cwd=Path(argv[1]).parents[2],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    records = [json.loads(x) for x in (run / "driver.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == list(range(1, steps + 1))
    assert all(
        math.isfinite(r["data"]["actor/grad_norm"])
        and r["data"]["selfrl/parameter_move_l2"] > 0
        for r in records
    )
    (run / "completed.json").write_text(json.dumps({"steps": steps}) + "\n")


if __name__ == "__main__":
    train(sys.argv[1])

"""Continue from the native step-10 checkpoint with the measured NCCL transport."""

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

from rollout_resume import capture
from train import HERE, ROOT, TRANSPORT_ENV


def systemctl(*args, check=True):
    return subprocess.run(["systemctl", "--user", *args], check=check)


def launch(unit, args):
    subprocess.run(["systemd-run", "--user", f"--unit={unit}", *args], check=True)


def verify_checkpoint(step):
    folder = ROOT / "checkpoints" / f"global_step_{step}"
    files = [folder / "data.pt"]
    files.extend(folder / "actor" / f"{kind}_world_size_2_rank_{rank}.pt"
                 for kind in ("model", "optim", "extra_state") for rank in range(2))
    assert all(zipfile.is_zipfile(p) for p in files)
    complete = [json.loads(row)["step"] for row in (ROOT / "driver.jsonl").read_text().splitlines()]
    return complete[:step] == list(range(1, step + 1))


def idle_probe(name):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", NCCL_CUMEM_ENABLE="0",
               NCCL_DEBUG="WARN", OPD_PROBE_TRANSPORT=name)
    env.update(TRANSPORT_ENV[name])
    call = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
            str(HERE / "transport_probe.py")]
    result = subprocess.run(["timeout", "-k", "4s", "35s", *call], env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    with (ROOT / "nccl-idle-probe.log").open("a") as log:
        log.write(f"\nTransport {name}, exit {result.returncode}\n{result.stdout}")
    if result.returncode == 0:
        return next(json.loads(line) for line in result.stdout.splitlines() if line.startswith('{"transport":'))
    return None


def transport_choice():
    results = [idle_probe(name) for name in ("default", "shm-copy", "pcie")]
    default = results[0]
    chosen = "default"
    if default:
        baseline = {(m["operation"], m["shard_mib"]): m["median_ms"] for m in default["measurements"]}
        score = 1.0
        for result in filter(None, results[1:]):
            ratios = [m["median_ms"] / baseline[m["operation"], m["shard_mib"]] for m in result["measurements"]]
            largest = [ratio for ratio, value in zip(ratios, result["measurements"], strict=True)
                       if value["shard_mib"] == 32]
            if max(largest) < 1 and sum(ratios) / len(ratios) < score:
                score = sum(ratios) / len(ratios)
                chosen = result["transport"]
    (ROOT / "transport_benchmark.json").write_text(json.dumps(
        dict(checkpoint_step=10, idle_results=results, chosen=chosen), indent=2,
    ) + "\n")
    return chosen


def main():
    step = 10
    if not (ROOT / f"rollout-state-{step}.json").exists():
        shutil.copyfile(HERE / "rollout_resume.py", ROOT / "backend/rollout_resume.py")
        capture(step)
    tracker = ROOT / "checkpoints/latest_checkpointed_iteration.txt"
    while not (tracker.is_file() and tracker.read_text().strip() == str(step) and verify_checkpoint(step)):
        systemctl("is-active", "--quiet", "opd-r1gd-train")
        time.sleep(1)
    print("Step 10 native checkpoint, training log and rollout RNG verified", flush=True)

    # The eval service is still waiting on the original training service.
    systemctl("stop", "opd-r1gd-eval")
    systemctl("stop", "opd-r1gd-train")
    chosen = transport_choice()
    print(f"Selected {chosen} transport. Resuming native model and optimizer state at step 10.", flush=True)
    launch("opd-r1gd-fast", [sys.executable, str(HERE / "train.py"), "--resume", "--transport", chosen])
    launch("opd-r1gd-eval-fast", [
        "/bin/bash", "-ec",
        'while systemctl --user is-active --quiet opd-r1gd-fast; do sleep 6; done; '
        'test "$(cat "$1/checkpoints/latest_checkpointed_iteration.txt")" = 50; '
        '"$2" "$3/evaluate.py"; exec "$2" "$3/archive.py"',
        "bash", str(ROOT), sys.executable, str(HERE),
    ])


if __name__ == "__main__":
    main()

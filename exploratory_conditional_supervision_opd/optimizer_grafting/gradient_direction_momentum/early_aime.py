"""Pause R1 at the verified step-20 recovery point and evaluate step 10."""

import json
import subprocess
import sys
import time

from archive import evaluation
from train import HERE, ROOT

TRAINING_UNIT = "opd-r1gd-fast"
TRAINING_QUEUES = (
    "opd-r1gd-eval-fast",
    "opd-r1gd-rng25-current",
    "opd-r1gd-rng50",
    "opd-r1gd-audit-checkpoints",
    "opd-r1gd-checkpoint-memory",
)


def wait_for_checkpoint():
    tracker = ROOT / "checkpoints/latest_checkpointed_iteration.txt"
    receipt = ROOT / "checkpoint-20-verified.json"
    while not receipt.is_file():
        subprocess.run(["systemctl", "--user", "is-active", "--quiet", TRAINING_UNIT], check=True)
        time.sleep(2)
    audit = json.loads(receipt.read_text())
    assert tracker.read_text().strip() == "20"
    assert audit["step"] == 20 and audit["loader_cursor"] == 1280
    assert audit["rollout_rng_sha256"]


def pause_training():
    # Release the GPU slots only after the native checkpoint, data cursor and RNG are durable.
    for unit in TRAINING_QUEUES:
        subprocess.run(["systemctl", "--user", "stop", unit], check=True)
    subprocess.run(["systemctl", "--user", "stop", TRAINING_UNIT], check=True)
    target = ROOT / "paused-after-20.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(checkpoint=20, requested_evaluation=10, resume="wait_for_user"),
                               indent=2) + "\n")
    temp.replace(target)


def main():
    paused = ROOT / "paused-after-20.json"
    if not paused.exists():
        wait_for_checkpoint()
        pause_training()
    subprocess.run([sys.executable, str(HERE / "evaluate.py"), "--only", "10"], check=True)
    evaluation(steps=(10,), output_prefix="step10-")


if __name__ == "__main__":
    main()

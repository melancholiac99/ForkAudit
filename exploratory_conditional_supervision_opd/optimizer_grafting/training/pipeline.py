import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from train import ROOT, HERE, ORIGINAL


def run(file, *args, **env):
    subprocess.run(
        [sys.executable, str(HERE / file), *map(str, args)],
        check=True,
        env=dict(os.environ, **env),
    )


def mark(msg):
    tmp = ROOT / "status.partial"
    tmp.write_text(msg + "\n")
    tmp.replace(ROOT / "status")
    print(msg, flush=True)


def smoke():
    src = ROOT / "smoke"
    path = src / "snapshots/1"
    deadline = time.monotonic() + 900
    while not (src / "completed.json").exists():
        if time.monotonic() > deadline:
            raise RuntimeError("missing smoke completion")
        time.sleep(5)
    line = json.loads((src / "driver.jsonl").read_text().splitlines()[0])["data"]
    old = json.loads((ORIGINAL / "training_log.jsonl").read_text().splitlines()[0])[
        "data"
    ]
    assert line["selfrl/response_tokens"] == old["selfrl/response_tokens"]
    assert abs(line["actor/grad_norm"] / old["actor/grad_norm"] - 1) < 0.01
    mark("validating complete single-step checkpoint and genuine Adam moments")
    if not (path / "verified.json").exists():
        run("restore.py", path)
    smoke_bytes = sum(p.stat().st_size for p in path.glob("*.bin"))
    (ROOT / "smoke_verified.json").write_text(
        json.dumps(
            dict(
                bytes=smoke_bytes,
                grad_norm=line["actor/grad_norm"],
                move=line["selfrl/parameter_move_l2"],
                tokens=line["selfrl/response_tokens"],
            )
        )
        + "\n"
    )
    # These validated, temporary smoke weights duplicate a fresh formal initialization.
    for p in path.glob("*.bin"):
        p.unlink()


def main():
    if not (ROOT / "smoke_verified.json").exists():
        smoke()
    if not (ROOT / "formal/completed.json").exists():
        mark("formal A + blockwise graft, 50 updates from Base")
        run("train.py", "formal")
    mark("checking five same-history held-out updates")

    def probes(pair):
        gpu, steps = pair
        for step in steps:
            if not (ROOT / f"probe-{step}.json").exists():
                run(
                    "probe.py",
                    step,
                    CUDA_VISIBLE_DEVICES=str(gpu),
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                )

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(probes, [(0, [1, 10, 50]), (1, [5, 25])]))
    mark("exporting verified step 50 for historical long evaluation")
    export = ROOT / "export"
    if not (export / "verified.json").exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "verl.model_merger",
                "merge",
                "--backend",
                "fsdp",
                "--local_dir",
                str(ROOT / "formal/checkpoints/global_step_50/actor"),
                "--target_dir",
                str(export),
            ],
            check=True,
            env=dict(os.environ, PYTHONPATH=str(ROOT / "formal/backend")),
        )
        assert list(export.glob("*.safetensors"))
        (export / "verified.json").write_text('{"step":50}\n')
    student = ROOT / "student"
    if not student.exists():
        student.symlink_to(ORIGINAL.parent / "student")
    mark("long evaluation on four lanes; reuse verified shards")
    run("evaluate.py")
    run("report.py")
    mark("complete: five checkpoint diagnostics and twelve long evaluation receipts")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        mark("failed: " + repr(exc))
        raise

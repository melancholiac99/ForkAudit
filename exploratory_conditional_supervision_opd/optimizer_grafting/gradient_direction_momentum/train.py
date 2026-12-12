"""Run one new trajectory using the archived Momentum training stack."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/data5/ForkAudit/r1-gradient-direction-momentum")
REFERENCE = Path.home() / ".local/share/ForkAudit/momentum-formal50"
SHORT = Path("/tmp/opd-r1gd")
CHECKPOINT_STEPS = (10, 25, 50)
RECOVERY_STEP = 20
TRANSPORT_ENV = {
    "default": {},
    "shm-copy": {
        "NCCL_P2P_DISABLE": "1",
        "NCCL_SHM_USE_CUDA_MEMCPY": "1",
        "NCCL_SHM_MEMCPY_MODE": "3",
        "NCCL_PROTO": "Simple",
    },
    "pcie": {"NCCL_P2P_LEVEL": "PHB"},
}


def patch(path, old, new):
    source = path.read_text()
    assert source.count(old) == 1, (path, old)
    path.write_text(source.replace(old, new))


def configure():
    backend = ROOT / "backend"
    if backend.exists():
        return backend
    shutil.copytree(REFERENCE / "backend", backend, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(HERE / "optimizer.py", backend / "graft.py")
    shutil.copyfile(HERE / "fixed_probe.py", backend / "fixed_probe.py")
    actor = backend / "verl/workers/actor/dp_actor.py"
    patch(actor, "append_to_dict(metrics, mini_batch_metrics)", """
                mini_batch_metrics.update(self.direction_metrics)
                append_to_dict(metrics, mini_batch_metrics)""".lstrip())
    trainer = backend / "verl/trainer/ppo/ray_trainer.py"
    patch(trainer, "                            actor_output = self.actor_rollout_wg.update_actor(batch)", """                            if self.global_steps == 1:
                                from fixed_probe import measure
                                with marked_timer("fixed_prefix_base", timing_raw):
                                    metrics["opd/fixed_prefix_base"] = measure(self.actor_rollout_wg)
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        from fixed_probe import measure
                        with marked_timer("fixed_prefix", timing_raw):
                            metrics["opd/fixed_prefix_loss"] = measure(self.actor_rollout_wg)""")
    return backend


def resume_checkpoint(log_path):
    checkpoints = ROOT / "checkpoints"
    step = int((checkpoints / "latest_checkpointed_iteration.txt").read_text())
    assert step in (*CHECKPOINT_STEPS, RECOVERY_STEP) and step < 50
    folder = checkpoints / f"global_step_{step}"
    state_files = [folder / "data.pt"]
    state_files.extend(
        folder / "actor" / f"{kind}_world_size_2_rank_{rank}.pt"
        for rank in range(2) for kind in ("model", "optim", "extra_state")
    )
    assert all(zipfile.is_zipfile(path) for path in state_files)

    # A failed process can have logged extra steps past the durable checkpoint.
    rows = log_path.read_text().splitlines(keepends=True)
    assert [json.loads(row)["step"] for row in rows[:step]] == list(range(1, step + 1))
    if len(rows) > step:
        backup = log_path.with_name(f"driver.before-resume-{time.time_ns()}.jsonl")
        shutil.copyfile(log_path, backup)
        pending = log_path.with_suffix(".tmp")
        pending.write_text("".join(rows[:step]))
        pending.replace(log_path)
    return step, folder


def prepare_rollout_restore(backend, step):
    rollout_file = ROOT / f"rollout-state-{step}.json"
    if not rollout_file.exists():
        return None
    states = json.loads(rollout_file.read_text())
    assert states["step"] == step
    assert [s["rank"] for s in states["ranks"]] == [0, 1]
    assert all(s["requests"] == step * 32 and s["rng"] for s in states["ranks"])
    shutil.copyfile(HERE / "rollout_resume.py", backend / "rollout_resume.py")
    workers = backend / "verl/workers/fsdp_workers.py"
    marker = "from rollout_resume import restore"
    if marker not in workers.read_text():
        old = """        self.checkpoint_manager.load_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
        )

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)"""
        new = old.replace(
            "        if self._is_offload_param:",
            """        rollout_file = os.environ.get("OPD_ROLLOUT_STATE_FILE")
        if rollout_file and self._is_actor:
            from rollout_resume import restore
            restore(self, local_path, rollout_file)

        if self._is_offload_param:""",
        )
        patch(workers, old, new)
    return rollout_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--transport", choices=TRANSPORT_ENV, default="default")
    parser.add_argument("--checkpoint-recovery", action="store_true")
    options = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    if not SHORT.exists():
        SHORT.symlink_to(ROOT)
    assert SHORT.resolve() == ROOT
    for name in ("tmp", "cache", "hf"):
        (ROOT / name).mkdir(exist_ok=True)
    log_path = ROOT / "driver.jsonl"
    backend = configure()
    save_steps = CHECKPOINT_STEPS
    if options.checkpoint_recovery:
        from checkpoint_recovery import prepare
        prepare(backend)
        save_steps = (*save_steps, RECOVERY_STEP)
    config = json.loads((REFERENCE / "config.json").read_text())
    argv = [
        value.replace(str(REFERENCE), str(ROOT)).replace("/tmp/opd-m50", str(SHORT))
        for value in config["argv"]
    ]
    for key in ("trainer.n_gpus_per_node", "+ray_kwargs.ray_init.num_gpus"):
        index, = [i for i, item in enumerate(argv) if item.startswith(key + "=")]
        argv[index] = key + "=2"
    rollout_file = None
    if options.resume:
        step, folder = resume_checkpoint(log_path)
        rollout_file = prepare_rollout_restore(backend, step)
        if options.transport != "default":
            assert rollout_file, "A planned transport switch requires the original rollout RNG"
        index, = [i for i, item in enumerate(argv) if item.startswith("trainer.resume_mode=")]
        argv[index] = "trainer.resume_mode=resume_path"
        argv.append(f"trainer.resume_from_path={folder}")
    else:
        assert not log_path.exists(), "Use --resume with a verified checkpoint"
        step = 0
        config["argv"] = argv.copy()
        config["reference_config_sha256"] = subprocess.check_output(
            ["sha256sum", str(REFERENCE / "config.json")], text=True,
        ).split()[0]
        (ROOT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    minimum_free_gib = 14 * sum(s > step for s in save_steps) + 5
    assert shutil.disk_usage(ROOT).free >= minimum_free_gib * 1024**3
    transport = TRANSPORT_ENV[options.transport]
    argv.extend(f"+ray_kwargs.ray_init.runtime_env.env_vars.{k}={json.dumps(v)}" for k, v in transport.items())
    if options.resume or transport:
        launch_record = ROOT / f"launch-from-{step}-{time.time_ns()}.json"
        launch_record.write_text(json.dumps(dict(start_step=step, transport=options.transport,
                                                rollout_rng_restored=rollout_file is not None,
                                                checkpoint_recovery=options.checkpoint_recovery,
                                                argv=argv), indent=2) + "\n")
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="0,1", OPD_FIXED_MOMENTUM_LR=str(config["alpha"]),
        OPD_FIXED_PROBE=str(ROOT / "fixed.pt"), GRAFT_RUN=str(ROOT),
        PYTHONPATH=f"{backend}:{Path(argv[1]).parent}", HF_HUB_OFFLINE="1", WANDB_MODE="disabled",
        VERL_FILE_LOGGER_PATH=str(log_path), TMPDIR=str(ROOT / "tmp"),
        XDG_CACHE_HOME=str(ROOT / "cache"), HF_HOME=str(ROOT / "hf"), OPD_MIN_FREE_GB=str(minimum_free_gib),
    )
    env.update(transport)
    if rollout_file:
        env["OPD_ROLLOUT_STATE_FILE"] = str(rollout_file)
    assert (ROOT / "fixed.pt").is_file()
    with (ROOT / "launch.log").open("a") as log:
        subprocess.run(argv, cwd=Path(argv[1]).parents[2], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()

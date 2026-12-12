"""Run one new trajectory using the archived Momentum training stack."""

import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = Path("/mnt/data5/ForkAudit/r1-gradient-direction-momentum")
REFERENCE = Path.home() / ".local/share/ForkAudit/momentum-formal50"
SHORT = Path("/tmp/opd-r1gd")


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


def main():
    ROOT.mkdir(exist_ok=True)
    if not SHORT.exists():
        SHORT.symlink_to(ROOT)
    assert SHORT.resolve() == ROOT
    for name in ("tmp", "cache", "hf"):
        (ROOT / name).mkdir(exist_ok=True)
    log_path = ROOT / "driver.jsonl"
    assert not log_path.exists(), "Inspect the latest checkpoint before restarting"
    assert shutil.disk_usage(ROOT).free >= 47 * 1024**3
    backend = configure()
    config = json.loads((REFERENCE / "config.json").read_text())
    argv = [
        value.replace(str(REFERENCE), str(ROOT)).replace("/tmp/opd-m50", str(SHORT))
        for value in config["argv"]
    ]
    for key in ("trainer.n_gpus_per_node", "+ray_kwargs.ray_init.num_gpus"):
        index, = [i for i, item in enumerate(argv) if item.startswith(key + "=")]
        argv[index] = key + "=2"
    config["argv"] = argv
    config["reference_config_sha256"] = subprocess.check_output(
        ["sha256sum", str(REFERENCE / "config.json")], text=True,
    ).split()[0]
    (ROOT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="0,1", OPD_FIXED_MOMENTUM_LR=str(config["alpha"]),
        OPD_FIXED_PROBE=str(ROOT / "fixed.pt"), GRAFT_RUN=str(ROOT),
        PYTHONPATH=f"{backend}:{Path(argv[1]).parent}", HF_HUB_OFFLINE="1", WANDB_MODE="disabled",
        VERL_FILE_LOGGER_PATH=str(log_path), TMPDIR=str(ROOT / "tmp"),
        XDG_CACHE_HOME=str(ROOT / "cache"), HF_HOME=str(ROOT / "hf"), OPD_MIN_FREE_GB="47",
    )
    assert (ROOT / "fixed.pt").is_file()
    with (ROOT / "launch.log").open("a") as log:
        subprocess.run(argv, cwd=Path(argv[1]).parents[2], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()

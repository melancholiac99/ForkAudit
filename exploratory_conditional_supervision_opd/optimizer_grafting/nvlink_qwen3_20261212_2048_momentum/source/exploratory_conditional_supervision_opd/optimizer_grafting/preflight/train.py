"""Stage the historical complete-A veRL trainer for a fresh matched run."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "exploratory_selfrl_opd"))
from chunked_head import adapt


def replace_once(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"Backend differs at expected hook in {path}")
    path.write_text(text.replace(old, new))


def check_checkpoint(checkpoint, gpus):
    expected = [checkpoint / "data.pt"]
    expected.extend(checkpoint / "actor" / f"{kind}_world_size_{gpus}_rank_{rank}.pt"
                    for rank in range(gpus) for kind in ("model", "optim", "extra_state"))
    if any(not path.is_file() or path.stat().st_size == 0 for path in expected):
        raise ValueError(f"Incomplete {gpus}-rank checkpoint at {checkpoint}")


def prepare(args):
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    sys.path.insert(0, str(args.reference))
    from opd.backends import backend_path

    vendor = out / "backend"
    shutil.copytree(backend_path("verl-full"), vendor,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    actor = vendor / "verl/workers/actor/dp_actor.py"
    workers = vendor / "verl/workers/fsdp_workers.py"
    rollout_config = vendor / "verl/workers/config/rollout.py"
    replace_once(rollout_config, '    mode: str = "sync"\n',
                 '    mode: str = "sync"\n    seed: int = 0\n')
    adapt(actor, workers)
    shutil.copyfile(REPO / "exploratory_selfrl_opd/chunked_head.py", vendor / "selfrl_chunked_head.py")
    shutil.copyfile(HERE / "optimizer.py", vendor / "qwen_grafting_optimizer.py")
    if args.arm == "momentum":
        shutil.copyfile(HERE / "momentum_step.py", vendor / "qwen_momentum_step.py")
    update_module = "qwen_momentum_step" if args.arm == "momentum" else "qwen_grafting_optimizer"
    replace_once(actor, "            self.actor_optimizer.step()",
                 f"            from {update_module} import step\n            step(self)")
    replace_once(actor,
                 f"            self.actor_optimizer.zero_grad()\n        else:\n            from {update_module}",
                 f"            raise FloatingPointError('Nonfinite actor gradient')\n        else:\n            from {update_module}")
    driver = vendor / "verl/trainer/ppo/ray_trainer.py"
    replace_once(driver,
                 "reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)",
                 'reward_tensor = batch.batch["rm_scores"].detach()\n                            reward_extra_infos_dict = {}')
    replace_once(driver, 'batch.batch["true_reward_score"] = reward_tensor',
                 'batch.batch["true_reward_score"] = torch.zeros_like(batch.batch["responses"], dtype=torch.float32)')
    if args.save_steps:
        checkpoint_steps = tuple(sorted(set(args.save_steps)))
        condition = "is_last_step or self.global_steps % self.config.trainer.save_freq == 0 or esi_close_to_expiration"
        replace_once(driver, condition,
                     f"{condition} or self.global_steps in {checkpoint_steps!r}")
    source = driver.read_text()
    first = "                        # --- C_align diagnostic:"
    last = "                        # --- Top-K Metrics Analysis (Chunked) ---"
    if source.count(first) != 1 or source.count(last) != 1:
        raise ValueError("Backend differs at the archived covariance diagnostics")
    start = source.index(first)
    end = source.index(last, start)
    driver.write_text(source[:start] + source[end:])
    for path in (actor, workers, driver, rollout_config):
        compile(path.read_text(), str(path), "exec")
    (out / "tmp").mkdir()
    (out / "cache").mkdir()
    (out / "hf").mkdir()
    ray_dir = tempfile.mkdtemp(prefix="fa-qg-", dir="/tmp")
    historic = json.loads((HERE.parent / "training/formal_argv.json").read_text())[2:]
    opts = {item.split("=", 1)[0]: item.split("=", 1)[1] for item in historic}
    context_length = int(opts["data.max_prompt_length"]) + args.max_response_length
    opts.update({
        "data.max_response_length": str(args.max_response_length),
        "data.train_files": str(args.data), "data.val_files": json.dumps([str(args.validation)]),
        "data.filter_overlong_prompts_workers": "8",
        "+data.apply_chat_template_kwargs.enable_thinking": "False",
        "actor_rollout_ref.model.path": str(args.student),
        "reward_model.model.path": str(args.teacher),
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": str(args.actor_max_tokens_per_gpu),
        "actor_rollout_ref.rollout.max_num_batched_tokens": "8192",
        "actor_rollout_ref.rollout.max_model_len": str(context_length),
        "+actor_rollout_ref.rollout.val_kwargs.max_tokens": str(args.max_response_length),
        "actor_rollout_ref.rollout.gpu_memory_utilization": "0.45",
        "actor_rollout_ref.rollout.enforce_eager": str(not args.rollout_cuda_graph),
        "trainer.experiment_name": f"qwen3-gen1-{args.arm}",
        "trainer.n_gpus_per_node": str(args.gpus),
        "trainer.validation_data_dir": str(out / "validation"),
        "trainer.default_local_dir": str(out / "checkpoints"),
        "trainer.total_training_steps": str(args.steps),
        "trainer.save_freq": str(25 if args.steps == 50 else args.steps if args.steps > 1 or args.save_steps else -1),
        "actor_rollout_ref.actor.checkpoint.save_contents": "[model,optimizer,extra]",
        "+ray_kwargs.ray_init._temp_dir": ray_dir,
        "ray_kwargs.ray_init.num_gpus": str(args.gpus),
        "hydra.run.dir": str(out / "hydra"),
    })
    if context_length > 4096:
        opts["actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu"] = str(context_length)
        opts["actor_rollout_ref.ref.log_prob_max_token_len_per_gpu"] = str(context_length)
    if args.disable_activation_offload:
        opts["actor_rollout_ref.model.enable_activation_offload"] = "False"
    if args.resume_from:
        opts.update({"trainer.resume_mode": "resume_path",
                     "trainer.resume_from_path": str(args.resume_from)})
    student_config = json.loads((args.student / "config.json").read_text())
    if not student_config.get("tie_word_embeddings"):
        raise ValueError("Qwen3 first-generation run expects tied embeddings")
    python = Path(sys.executable)
    include = python.parent.parent / "python-dev/usr/include"
    env = dict(os.environ, PATH=str(python.parent) + os.pathsep + os.environ["PATH"],
               PYTHONPATH=os.pathsep.join((str(vendor), str(args.reference / "training/runtime"))),
               OPD_OPTIMIZER_ARM=args.arm, OPD_OPTIMIZER_RUN=str(out),
               VERL_FILE_LOGGER_PATH=str(out / "driver.jsonl"), HF_HUB_OFFLINE="1",
               TMPDIR=ray_dir, XDG_CACHE_HOME=str(out / "cache"), HF_HOME=os.environ.get("HF_HOME", str(out / "hf")),
               WANDB_MODE="disabled", OMP_NUM_THREADS="2",
               CPATH=os.pathsep.join(p for p in (str(include / "python3.12"), str(include),
                                                 os.environ.get("CPATH")) if p),
               OPD_MIN_FREE_GB="40")
    if args.rollout_cuda_graph:
        env["VLLM_CACHE_ROOT"] = str(out.parent / "vllm-cache")
    argv = [str(python), str(args.reference / "training/runtime/train_entry.py"),
            *(f"{k}={v}" for k, v in opts.items())]
    (out / "argv.json").write_text(json.dumps(argv, indent=2) + "\n")
    transport_keys = ("NCCL_P2P_LEVEL", "NCCL_SHM_USE_CUDA_MEMCPY",
                      "NCCL_P2P_USE_CUDA_MEMCPY", "NCCL_MIN_NCHANNELS",
                      "NCCL_ALGO", "NCCL_PROTO")
    transport = {key: env[key] for key in transport_keys if key in env}
    (out / "transport.json").write_text(json.dumps(transport, indent=2) + "\n")
    return argv, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "student", "teacher", "data", "validation", "output"):
        parser.add_argument(name, type=lambda raw: Path(raw).resolve())
    parser.add_argument("--arm", choices=["adam", "graft", "momentum"], required=True)
    parser.add_argument("--steps", type=int, choices=[1, 2, 10, 50], required=True)
    parser.add_argument("--configure-only", action="store_true")
    parser.add_argument("--save-steps", nargs="+", type=int, default=(),
                        help="Also save a full checkpoint at these absolute training steps")
    parser.add_argument("--resume-from", type=lambda raw: Path(raw).resolve())
    parser.add_argument("--gpus", type=int, choices=[2, 4], default=4)
    parser.add_argument("--max-response-length", type=int, choices=[2048, 7168], default=2048)
    parser.add_argument("--actor-max-tokens-per-gpu", type=int)
    parser.add_argument("--disable-activation-offload", action="store_true")
    parser.add_argument("--rollout-cuda-graph", action="store_true")
    args = parser.parse_args()
    context_length = 1024 + args.max_response_length
    if args.actor_max_tokens_per_gpu is None:
        args.actor_max_tokens_per_gpu = max(4096, context_length)
    if args.actor_max_tokens_per_gpu < context_length:
        parser.error("Actor packing must fit one maximum-length sequence")
    first = 1
    if args.resume_from:
        checkpoint = args.resume_from
        try:
            step = int(checkpoint.name.removeprefix("global_step_"))
        except ValueError:
            parser.error("--resume-from must point to a global_step_N checkpoint")
        if args.steps != 50 or step != 10 or not (checkpoint / "data.pt").is_file():
            parser.error("Continuation requires the complete ten-step checkpoint")
        check_checkpoint(checkpoint, args.gpus)
        previous = json.loads((checkpoint.parent.parent / "completed.json").read_text())
        if previous != {"arm": args.arm, "steps": step}:
            parser.error("Resume only the completed arm with its own optimizer state")
        first = step + 1
    if any(step not in range(first, args.steps + 1) for step in args.save_steps):
        parser.error("--save-steps must be in the updates performed by this invocation")
    cache = Path("/root/localstorage/forkaudit/direction-models")
    verified = cache / ".momentum-local-models-verified"
    if args.arm == "momentum" and not args.configure_only and verified.is_file():
        manifest = json.loads(verified.read_text())
        for attr in ("student", "teacher"):
            name = getattr(args, attr).name
            folder = cache / name
            receipt = folder / ".complete"
            if name in manifest and receipt.is_file() and all((folder / key).is_file() for key in manifest[name]):
                digests = json.loads(receipt.read_text())
                if all(digests.get(key) == value for key, value in manifest[name].items()):
                    setattr(args, attr, folder)
    argv, env = prepare(args)
    with (args.output / "resolved.yaml").open("w") as log:
        subprocess.run([*argv, "--cfg", "job", "--resolve"], env=env, stdout=log, check=True)
    if args.configure_only:
        return
    with (args.output / "launch.log").open("w") as log:
        subprocess.run(argv, env=env, cwd=args.reference, stdout=log, stderr=subprocess.STDOUT, check=True)
    receipts = [json.loads(line) for line in (args.output / "optimizer.jsonl").read_text().splitlines()]
    expected_steps = list(range(first, args.steps + 1))
    if [r["step"] for r in receipts] != expected_steps:
        raise ValueError("Incomplete optimizer updates")
    if any(r["update_norm"] <= 0 for r in receipts):
        raise ValueError("Unexpected zero parameter movement")
    metrics = [json.loads(line) for line in (args.output / "driver.jsonl").read_text().splitlines()]
    metrics = [row for row in metrics if "actor/grad_norm" in row["data"]]
    if [row["step"] for row in metrics] != expected_steps:
        raise ValueError("Incomplete training metrics")
    for row in metrics:
        for key in ("actor/grad_norm", "critic/advantages/mean_sum_over_k"):
            if not math.isfinite(row["data"][key]):
                raise ValueError(f"Nonfinite {key} at step {row['step']}")
        if row["data"]["actor/grad_norm"] <= 0:
            raise ValueError(f"Zero actor gradient at step {row['step']}")
    checkpoints = set(args.save_steps)
    if args.steps == 50:
        checkpoints.add(25)
    if args.steps > 1:
        checkpoints.add(args.steps)
    for step in sorted(checkpoints):
        check_checkpoint(args.output / "checkpoints" / f"global_step_{step}", args.gpus)
    (args.output / "completed.json").write_text(json.dumps(dict(arm=args.arm, steps=args.steps)) + "\n")


if __name__ == "__main__":
    main()

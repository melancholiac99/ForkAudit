# SelfRL-OPD-JustRL-RKL16

CPU preparation is separate from the GPU smoke, which is separate from formal training. The server's existing veRL environment is used via its interpreter; the pinned research backend is imported ahead of the environment's generic veRL. All paths in the resolved config refer to retained disks.

## CPU preparation

From this directory, after cloning the reference repository at the revision in reference_recipe.md into `/mnt/data3/ForkAudit/opd-reference-20261205`, run:

```bash
P=/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python
python assets.py
"$P" inspect_assets.py
"$P" prepare_data.py
"$P" train.py --stage smoke
"$P" train.py --stage formal
"$P" -m unittest -v test_objective
"$P" cpu_model_check.py
```

`assets.py` verifies Hub Git or LFS object IDs and supports range resumption. The separate artifact root is mounted at `/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd`. Verify the mount before fetching on a new server. The training source stream contains prompts only. data_audit.json lists exact row counts, exclusion reasons and test input hashes. Similarity checks detect identifiable textual overlap, not all paraphrases or base-model pretraining exposure.

## Four-GPU stage

```bash
"$P" train.py --stage smoke --execute
"$P" receipts.py smoke
"$P" train.py --stage formal --execute
"$P" receipts.py formal
```

The smoke uses real full-length settings and performs one optimizer update. Its weights are disposable. The formal job starts in another directory, from the initial Student. A later interrupted formal run can resume from a completed hundred-step checkpoint. Model-only checkpoints every 25 steps are for evaluation. Use the smoke's measured peak memory, timing and host/disk conditions before committing to the full run. Engine or host failures must be diagnosed before starting formal training.

## Measurement

Use the pinned backend's `python -m verl.model_merger merge --backend fsdp --local_dir "$ROOT/formal/checkpoints/global_step_100/actor" --target_dir "$ROOT/export/100"` for each evaluated snapshot (50, 100, 200, 300). Set PYTHONPATH to the artifact root's runtime/verl-full and set ROOT to the artifact root. Keep model shards and evaluation token archives on disk. Merge one snapshot at a time if space is tight.

Run `fixed_probe.py B` first to materialize the 100 B-generated probe prefixes; then run the same scorer for T and each evaluated snapshot. Set `E=/mnt/data/ForkAudit/math-opsd/conda-env/bin/python` for generation and official grading (math-verify 0.8.0). On each of four GPUs run `CUDA_VISIBLE_DEVICES=$lane "$E" benchmark.py "$state" "$task" "$lane"` (lane 0–3). Use B, T, 100, 200, 300 on all four tasks; step 50 on aime24. The independent official grader comes from the existing math-opsd checkout. Each shard validates its hash before reuse. Run `PYTHONPATH=/mnt/data3/ForkAudit/orth-plot-libs "$E" summarize.py` after the complete matrix. Its training, fixed probe, evaluation and cost artifacts feed the final research report.

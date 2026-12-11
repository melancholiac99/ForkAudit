# Complete-A OPD optimizer preflight

This preflight compares AdamW and first-generation tensorwise Grafting before a training comparison on a new student and teacher. The current implementation assumes a shared tokenizer and vocabulary, dense decoder-only Hugging Face models, and Student Top-16 supervision.

## Frozen replay

1. Select the first 64 distinct eligible training prompts in source order. Set the student chat template to non-thinking for Qwen3. Sample once per prompt at temperature 1 and top-p 1, with a 1,024-token prompt limit and a 2,048-token response limit. Assign folds with NumPy seed 42 and seed each rollout with 42 plus its source index in the selected batch.
2. Freeze generated token IDs, the 32/32 split, and the Base student's Top-16 IDs at every response position. Normalize student weights over those 16 IDs. Form detached complete-A advantages using the teacher and student log probabilities with full vocabulary normalization. Score with BF16 to form the source gradient. Scale half-batch source contributions by the valid response-token count of the original 64-question batch.
3. On each source half, sum gradients across devices and apply a global norm clip of 1. Compute an actual FP32 AdamW first step with learning rate 1e-6, epsilon 1e-8, betas (0.9, 0.999), and weight decay 0.01. Separately compute the Grafting assignment from the same starting weights and clipped gradient. Match the adaptive norm on each original logical tensor before applying decoupled weight decay. Count a tied input embedding and output head once.
4. Measure the actual clipped-ratio objective change on the other half with frozen Base support and detached advantages. Recompute the reference log probabilities at the FP32 Base. Report token-weighted held-out gains, their difference, and a paired prompt bootstrap interval using 10,000 resamples. Swap the halves and report both folds. The interval conditions on this rollout batch.

`rollouts.py` emits one JSON file per GPU. `replay.py` consumes the files with a single-node `torchrun` and emits a report including capture hashes, the model tying checks, and every logical tensor's matched norms. These two tools take local model, dataset, and result paths explicitly.

Run from this directory. Set `env_bin` to the environment's `bin` directory, `student` and `teacher` to the local Hugging Face model directories, `data` to the DAPO parquet, and `run` to a fresh result directory.

```bash
(
    pids=()
    for rank in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="$rank" "$env_bin/python" rollouts.py \
            "$student" "$data" "$run/rollout" --rank "$rank" --world-size 4 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    exit "$failed"
) && "$env_bin/torchrun" --standalone --nproc-per-node=4 replay.py \
    "$student" "$teacher" "$run/rollout" "$run/replay.json"
```

## Qwen3 training comparison

The new model pair is Qwen3-1.7B and Qwen3-4B-Non-Thinking-RL-Math-Step500. `train.py` uses the archived complete-A first-generation launcher as the starting configuration, with the verified veRL full backend in Top-16 mode and the existing chunked scoring head on both arms. The native actor keeps its own gradient clipping and AdamW state updates. The optimizer hook verifies which FSDP tensor owns the shared embedding, checks full shard coverage, and reports adaptive norm mismatch before decay at every Grafting step.

For both arms use the same official DAPO parquet in source order, seed 42, full-parameter four-GPU FSDP, batch 64, one response per prompt, a 2,048-token response limit, and the same optimizer settings. Use eager vLLM with a 3,072-token context and a 0.45 memory allocation fraction. Use actor packing up to 4,096 tokens per GPU and teacher CPU parameter offload to fit the four A100 40 GB devices. This retains the 64-question optimizer batch. The smoke is one fresh Grafting update. The two ten-step runs each start from the original Base and save model and optimizer state at step 10.

The criterion for starting the two ten-step runs is engineering validity. Replay direction and effect size are recorded independently. Compare both actual training curves, the realized update norms and the numerical receipts before deciding whether the ten-step runs justify continuation. Benchmark performance is a separate measurement.

For this server use the recovered Rethinking OPD training reference at `f541df2` as `reference` and the AIME24 parquet as `validation`. The runner saves the resolved config, logs, and optimizer receipts with each arm. Start in this directory and re-use the variables above.

```bash
set -e
"$env_bin/python" train.py "$reference" "$student" "$teacher" "$data" \
    "$validation" "$run/smoke" --arm graft --steps 1
for arm in adam graft; do
    "$env_bin/python" train.py "$reference" "$student" "$teacher" "$data" \
        "$validation" "$run/$arm-10" --arm "$arm" --steps 10
done
```

A continuation uses `--steps 50 --resume-from "$run/$arm-10/checkpoints/global_step_10"` with a new run directory and the same arm. The constant learning rate and restored optimizer and dataloader state preserve the schedule and batch order across the boundary. The vLLM process starts a new sampling stream when it restarts.

On the measured host the PCIe path involving GPU 2 or 3 was slow. To reproduce the matched fast-pair runs, set `CUDA_VISIBLE_DEVICES=0,1` and `NCCL_P2P_LEVEL=PHB` and add the following options to every `train.py` call, including a continuation.

```text
--gpus 2 --actor-max-tokens-per-gpu 8192 --disable-activation-offload
```

The launcher keeps gradient checkpointing enabled and records the selected transport overrides alongside the resolved config and receipts.

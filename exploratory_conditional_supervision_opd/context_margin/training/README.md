# Mean vs Difference training and evaluation

The four backends can be prepared on CPU using train.py ARM STAGE --root /path/with/space. ARM is Mean or Difference, STAGE is smoke or formal. Adding --execute runs the historical four-GPU stack; formal requires the corresponding smoke receipt. Use the repository's verl-agent interpreter. No execution or queue submission is implicit. Native reduction weights are inherited; this tests the specified pair advantages and does not enforce identical gradient norms.

After training, merge each global_step_50/actor with the historical verl.model_merger merge --backend fsdp --local_dir ... --target_dir ... using the generated backend on PYTHONPATH. With one GPU, run panel.py --forward ARM --model EXPORT --cache CACHE sequentially for both models. Run panel.py --cache CACHE --output results.json for the historical controls, new arms and interaction interval. Without --cache it audits historical predictions only. All directories for new output must be distinct from the existing sparse experiment.

For long benchmarks, put a student symlink to the original Base model in the evaluation root. In the historical benchmark Python environment, run task_eval.py --root EVAL_ROOT --shard ARM TASK LANE --model EXPORT with CUDA_VISIBLE_DEVICES set to a single device. Use each of aime24, aime25 and math500 and lanes 0–3. task_eval.py --root EVAL_ROOT verifies shards and prints paired task results. Each arm uses its own on-policy trajectories. Results conditional on the existing 32-question panel and seed 42 do not estimate training-seed variation.

CPU checks: test_channel.py, check_capture.py, panel.py, and prepare-only backend generation. Real GPU operator, optimizer update, merge, and benchmark calls still require runtime validation.

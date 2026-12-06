# One common batch, four updates

Use the original first 64 DAPO prompts, the initial student and a single shared 2048-cap rollout and teacher score pass. Replay one native ratio-loss update each for A, C, G and E. Use the existing C reconstruction, E subtraction, and G noise seed and chunking for step 1. Reset FP32 parameter shards, optimizer state, scheduler and RNG to the same initial state. No updated weights enter generation or a subsequent arm.

Measure the full-vocabulary logit gradient (exact tail squared mass), pre-clipping aggregated FSDP parameter gradient and directly observed AdamW parameter displacement. Compare all six pairs with L2 norms, cosine and relative L2 error using the first-listed arm as denominator. Show the effective actor reduction at the logit layer. Report the geometry of a single first step, with no threshold, model training run or benchmark. A reduction in discrepancy after the optimizer can motivate a scale-controlled causal test but cannot establish an optimizer effect on task accuracy.

## Reproduction

Run `test_measure.py`, `run.py` and `summarize.py` with the pinned SelfRL environment in that order. The runner copies the historical E smoke backend, uses its original actor and optimizer, and changes the first batch driver to replay the four advantages. The native argument list is archived in config.json. The runner expects a fresh measurement directory. results.json includes the input batch and patched backend hashes. The first attempt failed while serializing the AdamW hyperparameters. Its incomplete measurements are excluded. The restarted run reproduced the input, response mask, candidate IDs and student and teacher head scores byte for byte.

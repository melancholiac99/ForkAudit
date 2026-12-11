Run both long-response arms through step 50. Evaluate only 25 and 50 with the existing AIME protocol. Retain step 25 as the intermediate checkpoint and step 50 as the endpoint. Preserve the archived 10-step pilot separately. Continue the AdamW replay at its next committed checkpoint; replay Grafting from Base since its pilot lacks Adam moments. Both use the pilot learning rate, constant schedule, data, rollout and loss configuration. Record actual trajectories separately from the 10-step pilot.

2026-12-11, after host reboot: researcher requested all four A100s for evaluation
followed by four-rank Grafting, rather than overlapping two-rank training and
evaluation. AdamW completed with two ranks; report this environment difference.
Keep global batch 64, one response per prompt, TP1 rollout and the 8192 cap.
Preserve existing verified lanes and lane seeds. Permit the paired50 caller to
evaluate AIME25 at step 50 as specified without changing the historical runner's
default task guard. PCIe PHB for every pair, peer reads supported, NVLink inactive.

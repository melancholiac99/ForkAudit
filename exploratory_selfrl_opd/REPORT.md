# SelfRL-OPD-JustRL-RKL16 — CPU preflight

The formal run is at **0/300**. There are no benchmark results, training-speed measurements or real four-GPU memory measurements yet.

| Completed check | Measured outcome |
|---|---|
| Published assets | Both model files verified against their pinned Hub LFS SHA-256. Frozen teacher and student weights differ. Tokenizer files, native chat template, vocabulary IDs, generation config and tensor shapes match. |
| Real model path | One held-out 136-token prompt, four greedy student continuation tokens, all four aligned with an independent batched causal forward. Teacher scored the same combined IDs in BF16 with gradients disabled. |
| Objective | The published score builder and actual veRL policy loss passed scalar, detached-teacher, padding and analytic gradient checks on CPU. A miniature Qwen2 student updated in the separate optimizer fixture. |
| Data | 1,791,700 source rows, 17,398 unique raw prompts. After normalized duplicates, detectable overlap, length filtering and the 100-question holdout, 16,799 prompts remain for training. All training records omit answers. |
| Runtime | Official backend manifest verified. Both one-step and 300-step configurations rendered through the actual Hydra entry. Rollout dataclass instantiated with K=16 and seed 42. Four local benchmark inputs and the historical grader were read on CPU. |

The match screen excluded 22 candidate prompts for overlap, 469 for normalized duplication and 8 for length among the unique raw prompts. These checks identify textual overlaps and cannot rule out all forms of data contamination. Evidence is recorded in data_audit.json, asset_manifest.json, cpu_model_check.json and cpu_tests.txt. Full checkpoint shards and answer archives belong on the retained experiment disk.

The next measurement is a single disposable four-GPU update retaining the 21,000-token response budget. The formal run and benchmark matrix are separate from this receipt. Whether the baseline improves and retains its gain through step 300 remains open.

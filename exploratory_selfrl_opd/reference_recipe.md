# Reference configuration and local adaptations

The authors' release at f541df287e96486cbce10863ca75bdc010fca360 reconstructs r1_top16 from an archived full-logit launcher. It does not claim an exact historical command. The reported 39.9 to 51.9 is the macro of AIME24, AIME25 and AMC23 with eight decodes. Our third competition is HMMT25 and our sampling budgets differ. Compare our endpoints to our own B and T. [Paper](https://arxiv.org/abs/2610.11247) · [Release provenance](https://github.com/leizhao7/opd-learning-signals/blob/f541df287e96486cbce10863ca75bdc010fca360/docs/EXPERIMENTS.md)

| Setting | Reference and adopted value |
|---|---|
| Support | Student top 16, selected before the update |
| Token weights | Student probabilities renormalized on the selected support |
| Log-ratio | Difference of full-vocabulary student and teacher log-probabilities gathered on the support |
| Actor gradient | Detached top-16 advantage in the authors' on-policy ratio loss, one minibatch and one epoch. At ratio one the gradient is the weighted sum of full log-prob score gradients. Independently conditioning the teacher and differentiating a categorical RKL would change it. |
| Reduction | Reference token-mean aggregation and dynamic microbatch implementation |
| Optimizer | Full-parameter AdamW, 1e-6, constant, no warmup, betas .9/.999, decay .01, global norm clip 1 |
| Rollout | Student T=1, top-p=1, top-k unrestricted, 1,024 prompt, 21,000 response, 32,768 rollout engine context. Teacher T=1. |
| Batch | 64 questions, one response each, one optimizer update |
| Compute | Full-shard DP, BF16 inference/mixed precision, FP32 master weights. Actual peak memory pending device smoke. |

[Training appendix](https://github.com/leizhao7/opd-learning-signals/blob/f541df287e96486cbce10863ca75bdc010fca360/paper/tables/opd_training_config.tex) · [Actor implementation](https://github.com/leizhao7/opd-learning-signals/blob/f541df287e96486cbce10863ca75bdc010fca360/vendor/overlays/verl-full/verl/workers/actor/dp_actor.py) · [Recovered base settings](https://github.com/leizhao7/opd-learning-signals/blob/f541df287e96486cbce10863ca75bdc010fca360/configs/base.json)

We use four 40 GB A100s instead of the two-device convenience launcher, 300 updates instead of 200, seed 42, teacher microbatch fallback 1, and checkpoint interval 25. Generation and data seed are explicit. The native framework retains its data-parallel rank RNG handling. Data keep the original DAPO prompt, first-occurrence order, identifiable decontamination and an independent probe split. A second traversal supplies steps beyond one pass. Full state at hundreds; other checkpoints preserve model shards. Benchmark scoring runs outside the trainer. Training's conventional reward-model slot is a frozen language model. A scoped copy of the driver passes only its distillation scores, bypassing the legacy correctness-logging callback; the unused outcome logging field is zero. The support, advantages and policy loss remain the pinned implementation. The driver also logs diagnostic values and actual sharded parameter deltas. The frozen source tree is preserved.

The appendix calls the reduction a global valid-token mean. In the released actor, each dynamic microbatch first computes that mean locally, then scales it by microbatch sequence count divided by per-rank minibatch sequence count before backward. With unequal lengths this can differ from pooling every valid token on every rank into one denominator. We retain this implementation; changing the physical layout can change the partition. The frozen teacher scores the student-selected IDs with its own full-vocabulary normalizer.

The existing training environment has torch 2.8.0+cu128, vLLM 0.11.0, and Transformers 4.57.3. The release lists vLLM 0.11.0 and Transformers 4.57.6. Evaluation uses the separate historical math-verify 0.8.0 environment. The paper's nominal 1.5B model contains 1,777,088,000 serialized parameters in both weight files. Native tokenizer BOS=151646, EOS=pad=151643, think tags=151648/151649; generation BOS matches the tokenizer while model config lists BOS=151643. Explicit chat input IDs preserve the tokenizer convention.

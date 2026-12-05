# Short-prefix ordinary OPD

December 5, before short-run outcomes. Use the initial DeepSeek-R1-Distill-Qwen-1.5B and frozen hbx/JustRL-DeepSeek-1.5B, identical input tokens, DAPO training prompts and ordering, full-parameter four-rank FSDP, AdamW at constant 1e-6, batch 64, one on-policy rollout per question, seed 42 and released student Top-16 ratio loss. Retain natural EOS; a length stop keeps the last sampled token and receives ordinary token supervision without a synthetic EOS, terminal reward or penalty.

Run three disposable optimizer updates from initial weights at each cap, 1,024 then 2,048. Report first-step and warm (steps 2–3) times separately, response tokens, peak memory, generation, weight loading, student scoring, teacher scoring and actor update. Weight loading is timed inside the rollout switch; generation wall time includes the switch. Report total wall time per run including initialization separately. Then start a fresh 50-update baseline at 2,048, saving @25 and @50. An implementation failure is diagnosed before changing the configuration.

Compare base and @50 on the original long thinking protocols (AIME24, AIME25, HMMT25: 12 per question, cap 38,912; MATH-500: 2 per question, cap 32,768; identical grader, prompts and seeds). Report individual scores, equally weighted competition macro, generation lengths and offline budget curves. Primary exploratory positive signal: macro paired difference over the initial student with 95% lower bound above zero, bootstrap 10,000 times with seed 20261124 stratified by benchmark. Report uncertainty separately on MATH-500. A lack of clear gain is inconclusive. Future conditional arms require this same training cap, budget and evaluation conditions. No conditional arms scheduled.

References: [Fast OPD](https://arxiv.org/abs/2602.15260), [ESR](https://arxiv.org/abs/2605.27028), [One-Shot OPD](https://arxiv.org/abs/2609.04172). The prompt set remains unchanged.

2026-12-05 researcher amendment after the AIME24 results. Omit HMMT25, prioritize MATH-500, retain AIME25. Summarize the two AIME benchmarks equally and MATH-500 separately.

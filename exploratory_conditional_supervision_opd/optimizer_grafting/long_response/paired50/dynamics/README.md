Online metrics are response-token-weighted and use each student's own trajectories.
Entropy uses natural logs and the full vocabulary; grad_norm is pre-clip, threshold 1.
Parameter displacement is measured from actual optimizer parameter shards after the update,
including decay. Path length sums step distances, not endpoint distance. GPU-hours here
count logged step seconds × participating GPUs (AdamW 2, Grafting 4); exclude queue,
evaluation, job startup, failed attempts and time outside step timers. Not a billing total.
Peak allocated memory is the backend-reported worker statistic, not maximum physical GPU
occupancy. Cap-without-EOS and natural EOS are separate from length==8192.
Fixed replay uses the same 32 Base prefixes and Base teacher-weighted Top16 clipped surrogate
as the 8192 pilot; positive gain means improvement. KL(new||Base) and entropy use all logits.
Only Base/25/50 span this comparison; no claim of per-update held-out efficiency is possible
from sparse checkpoints. Interval gain / accumulated path length is a distinct estimand.
AIME budget accuracy grades truncated full generations (no new decoding).

At Grafting step 13 vs AdamW step 50, online token loss was 0.15180 vs
0.15136 and cumulative step GPU-hours were 1.45 (4 GPUs) vs 3.83 (2 GPUs).
These are measurements on different on-policy trajectories, not a 2.6×
speedup to matched held-out performance. Online entropy alone cannot establish
higher diversity on common prefixes. See online.csv for all 100 arm-steps,
including actual parameter movement, response tokens, lengths and EOS rates.

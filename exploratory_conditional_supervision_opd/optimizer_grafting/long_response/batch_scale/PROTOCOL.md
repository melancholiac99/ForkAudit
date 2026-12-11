Exploratory Base-only batch-size interaction; no training. Draw 128 distinct train prompts
(seed 7128); fixed 64/64 partition. One response per prompt, Base, temperature 1,
8192-token cap. Use existing disjoint 32-question Base long-response panel.
Recompute native Top16 token-mean surrogate in FP32, use unclipped gradients
weighted by actual response-token counts to construct C, then global norm clip 1,
AdamW or logical-tensor norm-matched Grafting (empty state, lr 1e-6, wd 0.01).
Report finite-step surrogate gains (positive is improvement), realized displacement,
and D128 - (DA+DB)/2 with paired question bootstrap, retaining token weighting.
Within each nonzero tensor select top ceil(nonzero/10) coordinates by training
magnitude; report held-out sign agreement and projection contribution. A and B
also check each other's selected coordinates. Input halves, union and six arms
are paired, not independent replicated training runs. The panel interval does not
quantify input-batch sampling uncertainty. No AIME or training claim.

Rank transfer (pre-result extension): fix source signs, logical-tensor nonzero
support, complete multiset of absolute Grafting updates and tensor step lengths
before FP32 assignment/decay. In each fold sort source magnitudes onto donor
absolute-gradient ranks within source support. Shuffle first and use stable sort
to break ties randomly; the unsorted shuffle is the matched random control.
One locked seed per fold/tensor, hash-derived from 7128. Record donor-zero counts
and actual displacements. Reuse original Graft and AdamW controls. Primary:
mean over A←B and B←A before paired prompt bootstrap on common H. Report borrowed
minus random, borrowed minus original, and recovery only if original minus random
has a positive lower paired bound. Results conditional on this split and shuffle.

Nested size-32 extension, specified after the size-64 controls were observed.
Keep original trajectory order, form quarters [0:32], [32:64], [64:96],
[96:128]. Independently form unclipped token-weighted gradients, then clip and
apply the same two optimizers at Base. Score the exact existing panel. Average
fold gains equally within size, then bootstrap paired questions for adjacent
size contrasts. One 128-prompt draw: no uncertainty over training draws or seeds.

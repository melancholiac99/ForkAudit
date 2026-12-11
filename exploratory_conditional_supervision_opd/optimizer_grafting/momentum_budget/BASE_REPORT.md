# Step 1: Adam tensor budgets versus global momentum

Same frozen first-generation history, 339 tensors, 32 fixed Base prefixes; no new training.
Held-out native-A surrogate gain (larger is better): Grafting 0.0298049;
global momentum 0.0320008. Global minus Grafting: +0.0021960
(paired question bootstrap 95% interval [+0.0001455, +0.0043584]).
Matched pre-decay adaptive norm 0.0358053; actual FP32 displacement:
Grafting 0.0358054, global 0.0358054.

This tests tensor-length allocation at one checkpoint. The global scalar uses the
reference optimizer's total norm; this is not a standalone tuned SGD training run.

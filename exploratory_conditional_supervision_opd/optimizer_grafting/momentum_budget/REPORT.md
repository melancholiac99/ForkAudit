# Step 25: Adam tensor budgets versus global momentum

Same frozen first-generation history, 339 tensors, 32 fixed Base prefixes; no new training.
Held-out native-A surrogate gain (larger is better): Grafting 0.0020477;
global momentum 0.0026608. Global minus Grafting: +0.0006130
(paired question bootstrap 95% interval [+0.0002445, +0.0010089]).
Matched pre-decay adaptive norm 0.0184618; actual FP32 displacement:
Grafting 0.0184618, global 0.0184618.

This tests tensor-length allocation at one checkpoint. The global scalar uses the
reference optimizer's total norm; this is not a standalone tuned SGD training run.

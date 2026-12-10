# Permuting only earlier batches at a fixed student

Four disjoint groups of four training prompts. Evaluate two orders on the same 32 held prompts. The current input Gram and gradient remain paired. Scales are fitted to a common full-vocabulary KL on the panel.

|Arm|Forward gain|Reverse gain|
|---|---:|---:|
|current|0.00056132|0.00048239|
|history_current|0.00052466|0.00057764|
|paired|0.00062487|0.00061292|
|shift_plus|0.00054756|0.00057749|
|shift_minus|0.00054610|0.00058869|
|joint|0.00062604|0.00062082|

|Order|Matched history compared with|Relative gain|Absolute difference [95% paired interval]|
|---|---|---:|---|
|forward|mean_shuffle|+14.27%|+0.00007804 [+0.00002843, +0.00014149]|
|forward|current|+11.32%|+0.00006355 [+0.00000398, +0.00013140]|
|forward|joint|-0.19%|-0.00000117 [-0.00001027, +0.00000764]|
|reverse|mean_shuffle|+5.12%|+0.00002983 [+0.00000844, +0.00005286]|
|reverse|current|+27.06%|+0.00013052 [+0.00007186, +0.00018116]|
|reverse|joint|-1.27%|-0.00000790 [-0.00001715, +0.00000128]|

Bootstrap intervals condition on these donor prompts. Both orderings reuse the same held questions. The pseudo-history holds weights fixed; actual training history is evaluated separately at updates 6, 11 and 26.

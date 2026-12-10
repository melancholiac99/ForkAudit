# Matched-KL output-head follow-up

Frozen complete-A objective gain on 32 questions per panel. The same held-question sets are used at both checkpoints. All methods within each panel match the actual full-vocabulary forward KL of the 1x Grafting update. Relative gains are percentages of Grafting objective improvement.

|Update|Panel|Method|Dose|Parameter length / Graft|Relative gain|Absolute difference [95% paired interval]|
|---|---|---|---:|---:|---:|---|
|1|original|graft|1.00000|1.0000|+0.00%|+0.00000000 [+0.00000000, +0.00000000]|
|1|original|cap3|0.95499|1.1599|+17.72%|+0.00028042 [+0.00019319, +0.00036824]|
|1|original|rank1|1.19898|1.1990|+18.82%|+0.00029791 [+0.00020313, +0.00039428]|
|1|original|full|0.25817|3.4308|+73.92%|+0.00116981 [+0.00079675, +0.00155114]|
|1|original|diag|0.26964|1.8667|+15.55%|+0.00024602 [+0.00012630, +0.00037051]|
|1|independent|graft|1.00000|1.0000|+0.00%|+0.00000000 [+0.00000000, +0.00000000]|
|1|independent|cap3|0.99059|1.2031|+17.81%|+0.00025584 [+0.00017329, +0.00034410]|
|1|independent|rank1|1.25448|1.2545|+18.68%|+0.00026838 [+0.00017706, +0.00036625]|
|1|independent|full|0.28410|3.7753|+105.71%|+0.00151836 [+0.00103339, +0.00204196]|
|1|independent|diag|0.27625|1.9125|+19.95%|+0.00028658 [+0.00015047, +0.00042202]|
|26|original|graft|1.00000|1.0000|+0.00%|+0.00000000 [+0.00000000, +0.00000000]|
|26|original|cap3|0.90178|1.1050|+7.52%|+0.00004237 [-0.00000329, +0.00008765]|
|26|original|rank1|1.14280|1.1428|+2.02%|+0.00001141 [-0.00004486, +0.00006405]|
|26|original|full|0.11903|1.6182|+15.83%|+0.00008924 [-0.00002110, +0.00020065]|
|26|original|diag|0.23324|1.4748|+20.30%|+0.00011445 [+0.00005920, +0.00017626]|
|26|independent|graft|1.00000|1.0000|+0.00%|+0.00000000 [+0.00000000, +0.00000000]|
|26|independent|cap3|0.95449|1.1696|+7.29%|+0.00003398 [-0.00000455, +0.00007227]|
|26|independent|rank1|1.23629|1.2363|+3.66%|+0.00001708 [-0.00003485, +0.00006322]|
|26|independent|full|0.12743|1.7323|+4.10%|+0.00001913 [-0.00006378, +0.00010908]|
|26|independent|diag|0.24394|1.5424|+14.35%|+0.00006694 [+0.00002856, +0.00011691]|

Prospective rank-one gate passed: False.

Intervals resample whole questions with a first-order adjustment for the common KL target, conditional on this one trajectory and donor Gram. Transferred-dose results in results.json apply the original panel scale to new prompts without recalibration. A rank-one correction here uses the exact leading eigenvector; production savings and online subspace tracking were not measured.

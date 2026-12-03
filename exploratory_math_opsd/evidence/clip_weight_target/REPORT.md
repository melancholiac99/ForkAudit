# OPSD position weights and teacher targets

Single training seed (42). Intervals use paired whole-question bootstrap; all four training rules are on-policy.

|Task|Model|Accuracy|Mean tokens|Median|P95|Capped|Missing|Tokens per correct|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|aime24|B|51.94%|16983|16256|31591|1.39%|0.83%|32694|
|aime24|R-noclip@100|48.61%|17123|17188|29908|0.56%|0.56%|35225|
|aime24|R-WeightOnly@100|49.17%|16718|17043|29020|0.83%|0.56%|34002|
|aime24|R-TargetOnly@100|44.44%|24238|23748|37831|4.17%|4.44%|54536|
|aime24|R@100|55.56%|20006|19210|34514|1.11%|0.83%|36010|
|aime24|R-lambda0@100|47.50%|17369|16981|30586|0.00%|0.00%|36567|
|nonthinking|B|73.70%|985|545|3054|0.50%|0.40%|1337|
|nonthinking|R-noclip@100|73.30%|1358|798|3775|0.80%|0.80%|1853|
|nonthinking|R-WeightOnly@100|88.00%|5222|3570|16384|5.60%|4.50%|5934|
|nonthinking|R-TargetOnly@100|60.50%|7744|5938|16384|22.40%|16.50%|12799|
|nonthinking|R@100|77.70%|3880|1675|16384|7.20%|7.40%|4993|
|nonthinking|R-lambda0@100|80.60%|3894|2489|15716|4.80%|5.10%|4831|

![Accuracy and cumulative correct candidates at each budget](budget_curves.png)

|Paired accuracy effect (pp)|AIME24 thinking|MATH-500 nonthinking|
|---|---:|---:|
|W_given_q|+0.56 [-5.28, +6.39]|+14.70 [+11.70, +17.70]|
|W_given_qU|+11.11 [+1.94, +20.83]|+17.20 [+13.40, +20.90]|
|T_given_1|-4.17 [-12.22, +3.33]|-12.80 [-16.70, -8.80]|
|T_given_Q|+6.39 [+1.67, +11.67]|-10.30 [-13.10, -7.60]|
|W_main|+5.83 [-0.28, +12.22]|+15.95 [+13.70, +18.15]|
|T_main|+1.11 [-3.19, +5.69]|-11.55 [-13.85, -9.30]|
|interaction|+10.56 [+1.67, +20.56]|+2.50 [-2.60, +7.50]|

## LoRA loss gradients

Five matched 32-response batches at each checkpoint; bucket projections use the first batch. Ratios below are descriptive averages over batches.

|State|Removed / retained L2|Cos(retained,removed)|Cos(full,retained)|Max relative additivity error|Q<.25 positions|Q<.25 signed projection|
|---|---:|---:|---:|---:|---:|---:|
|Base|5.585|0.718|0.790|0.0044|5.12%|0.302|
|R@100|27.756|0.061|0.097|0.0037|18.54%|0.630|

Budget curves rescore the same generated answers after truncation. Layer statistics, signed bucket projections, row counts and teacher/checkpoint fingerprints accompany this report. AdamW counterfactual steps were optional and omitted. Existing comparisons use one training seed; uncertainty across training seeds is unmeasured.

## Mechanism and budget

On aime24, changing only the position weight relative to Noclip gave +0.56 pp [-5.28, +6.39]. Changing only the teacher target gave -4.17 pp [-12.22, +3.33]. The interaction was +10.56 pp [+1.67, +20.56].
The W_main accuracy effect at the shortest archived budget was -0.14 pp [-1.25, +0.69], compared with +5.83 pp [-0.28, +12.22] at the full budget.
The T_main accuracy effect at the shortest archived budget was -1.53 pp [-3.75, -0.28], compared with +1.11 pp [-3.19, +5.69] at the full budget.

On nonthinking, changing only the position weight relative to Noclip gave +14.70 pp [+11.70, +17.70]. Changing only the teacher target gave -12.80 pp [-16.70, -8.80]. The interaction was +2.50 pp [-2.60, +7.50].
The W_main accuracy effect at the shortest archived budget was -12.80 pp [-14.95, -10.70], compared with +15.95 pp [+13.70, +18.15] at the full budget.
The T_main accuracy effect at the shortest archived budget was -6.00 pp [-8.30, -3.75], compared with -11.55 pp [-13.85, -9.30] at the full budget.

Weight-only improved on its full-FKL control with a positive paired lower bound in nonthinking. A position-shuffle follow-up would address the value of assigning each weight to its specific position. These two runs also change the overall gradient magnitude and the subsequent on-policy rollouts.

## Fixed-prefix comparison

|Model|Content positions|Entropy (nat)|Teacher FKL (nat)|Teacher top-1 agreement|
|---|---:|---:|---:|---:|
|R-WeightOnly|18118|1.3467|0.3035|80.16%|
|R-TargetOnly|18118|2.8787|0.8189|58.19%|

The LoRA audit measures aggregate gradients before optimizer preconditioning. The signed projections describe alignment with the full batch gradient. Loss of alignment alone does not establish harm to accuracy.

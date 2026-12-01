# Near/Far explicit repulsion

AIME24 thinking, 30 paired questions × 12 samples, one training seed. Absolute scores and paired effects in percentage points.

|Model|Accuracy [95% CI]|Mean tokens|Tokens per correct|Missing|Cap|
|---|---:|---:|---:|---:|---:|
|B|51.94 [38.33, 65.56]|16983|32694.304812834223|0.8%|1.4%|
|R@100|55.56 [41.67, 68.89]|20006|36010.36|0.8%|1.1%|
|R-extension@200|48.33 [34.72, 61.94]|19045|39403.91379310345|0.8%|1.4%|
|R-lambda0@100|47.50 [34.44, 60.56]|17369|36566.92397660819|0.0%|0.0%|
|R-NearRepel@100|53.61 [38.89, 68.06]|18902|35258.01554404145|0.3%|0.6%|
|R-NearRepel@200|49.17 [35.00, 63.33]|17636|35869.740112994354|0.0%|0.0%|
|R-FarRepel@100|50.83 [36.94, 64.44]|17319|34070.092896174865|0.6%|0.8%|
|R-FarRepel@200|46.94 [32.78, 60.83]|16207|34523.45562130178|0.3%|0.3%|
|R-lambda0@200|49.17 [35.83, 62.78]|15813|32162.542372881355|0.3%|0.3%|

|Effect|Step|Difference [95% CI]|
|---|---:|---:|
|Near_given_no_Far|100|+6.11 [-0.56, +13.06]|
|Near_given_Far|100|+4.72 [-0.83, +11.11]|
|Far_given_no_Near|100|+3.33 [-0.83, +7.50]|
|Far_given_Near|100|+1.94 [-2.50, +7.22]|
|interaction|100|-1.39 [-8.06, +6.11]|
|Near_given_no_Far|200|-0.00 [-6.11, +6.39]|
|Near_given_Far|200|+1.39 [-5.00, +7.22]|
|Far_given_no_Near|200|-2.22 [-9.17, +3.90]|
|Far_given_Near|200|-0.83 [-6.39, +5.28]|
|interaction|200|+1.39 [-6.94, +9.44]|

R-NearRepel 200 minus 100: -4.44 pp, 95% interval [-9.722222222222223, 0.27777777777777823].

R-FarRepel 200 minus 100: -3.89 pp, 95% interval [-9.166666666666666, 1.1111111111111112].

Full budget curves, correction events and difficulty strata are in final.json. Compare local logit budgets in training_windows.json and matched-prefix distributions in fixed_probe.json. Estimates include changes to on-policy rollouts and update magnitude.

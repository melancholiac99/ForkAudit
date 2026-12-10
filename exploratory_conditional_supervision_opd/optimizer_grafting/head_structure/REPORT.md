# Output-head finite intervention

Means on 32 archived current-prefix questions. All backbone tensors use the native Grafting update.

|Step|Head update|Mean objective gain|Fraction of Graft–Adam head gap recovered|
|---|---|---:|---:|
|1|graft|0.02765801|100.00%|
|1|adam_head|0.02677037|0.00%|
|1|row|0.02715958|43.85%|
|1|pseudo_row|0.02679510|2.79%|
|1|column|0.02679241|2.48%|
|1|pseudo_column|0.02673366|-4.14%|
|25|graft|0.00208143|100.00%|
|25|adam_head|0.00181888|0.00%|
|25|row|0.00195066|50.19%|
|25|pseudo_row|0.00183066|4.49%|
|25|column|0.00182261|1.42%|
|25|pseudo_column|0.00181282|-2.31%|

|Step|Real minus size-matched random|Mean paired difference|95% question interval|
|---|---|---:|---|
|1|row|+0.00036448|[+0.00025058, +0.00047644]|
|1|column|+0.00005875|[+0.00004424, +0.00007356]|
|25|row|+0.00011999|[+0.00010039, +0.00014105]|
|25|column|+0.00000979|[+0.00000663, +0.00001318]|

Bootstrap conditions on the three partitions and the same historical question panel. Each random control redistributes coordinates into groups of equal size. Row effects include token frequency and row-scale heterogeneity. These comparisons measure one update.

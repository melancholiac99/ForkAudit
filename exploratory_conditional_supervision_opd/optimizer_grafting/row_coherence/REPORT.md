# Token-row supervision coherence and finite updates

All comparisons fix the Grafting backbone and the output-head norm. Except for the complete Graft endpoint, the within-row directions are Adam directions. The Base panel contains 32 questions; each step-26 panel contains 16 questions. Values are actual improvements in the frozen full OPD objective.

|Method|Base|26 primary|26 sensitivity|
|---|---:|---:|---:|
|graft|0.02765801|0.00313667|0.00282237|
|adam|0.02677037|0.00281501|0.00243372|
|row|0.02715958|0.00296731|0.00261209|
|far|0.02711305|0.00283986|0.00246819|
|near|0.02711063|0.00287097|0.00248922|
|dose_far|0.02713080|0.00285924|0.00249060|
|dose_near|0.02711062|0.00287086|0.00248901|
|frequency|0.02696874|0.00286337|0.00249061|
|history|—|0.00295966|0.00259919|
|current|0.02715858|0.00292500|0.00255847|
|diagonal|0.02713139|0.00287736|0.00251879|

|Paired difference [95% question bootstrap]|Base|26 primary|26 sensitivity|
|---|---:|---:|---:|
|near minus far|-0.00000241 [-0.00001473, +0.00000975]|+0.00003110 [+0.00001749, +0.00004635]|+0.00002103 [+0.00000940, +0.00003305]|
|dose_near minus dose_far|-0.00002017 [-0.00003296, -0.00000762]|+0.00001163 [-0.00000290, +0.00002759]|-0.00000159 [-0.00001249, +0.00001019]|
|current minus diagonal|+0.00002719 [+0.00000434, +0.00005090]|+0.00004763 [+0.00002868, +0.00006791]|+0.00003969 [+0.00001470, +0.00006471]|
|row minus frequency|+0.00019084 [+0.00008166, +0.00029740]|+0.00010394 [+0.00007766, +0.00012660]|+0.00012148 [+0.00009504, +0.00015047]|
|row minus adam|+0.00038921 [+0.00023850, +0.00053826]|+0.00015230 [+0.00011517, +0.00018756]|+0.00017837 [+0.00014041, +0.00021971]|
|graft minus row|+0.00049843 [+0.00025601, +0.00074697]|+0.00016936 [+0.00011212, +0.00023070]|+0.00021027 [+0.00015163, +0.00027658]|
|row minus current|+0.00000100 [+0.00000047, +0.00000148]|+0.00004231 [+0.00002525, +0.00005923]|+0.00005362 [+0.00003223, +0.00007671]|
|row minus history|—|+0.00000764 [+0.00000020, +0.00001554]|+0.00001290 [+0.00000479, +0.00002167]|
|history minus current|—|+0.00003467 [+0.00001321, +0.00005528]|+0.00004072 [+0.00001492, +0.00006730]|

|Step|Eligible rows|Matched triples|Eligible head energy|Far / near head energy touched|Top 10 triples share of exact dose|
|---|---:|---:|---:|---:|---:|
|1|7215|2037|99.98%|4.98% / 5.21%|74.60%|
|26|6956|1973|99.87%|67.82% / 68.87%|48.17%|

Current uses the norm of the summed question gradients. Diagonal takes the square root of the sum of their squared norms, removing signed cross-question inner products before matching the energy over eligible rows. History uses the prior moment, with the same energy constraint. Frequency uses the square root of Top-16 occurrence counts. These comparisons measure sufficiency for one step. They do not establish a unique mechanism or a training algorithm. Intervals condition on the trained model, source batch, and fixed matches.

The registered near/far comparison allows a 1.25 amplitude ratio; dose_near/far is a follow-up equalizing each triple’s parameter movement before FP32 assignment. Base uses the historical donor replay, validated against native moments by fitted scale and relative error (checks1.json).

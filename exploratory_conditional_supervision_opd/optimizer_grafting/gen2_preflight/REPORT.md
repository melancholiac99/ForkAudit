# Second-generation Grafting screen

Complete A objective gains after a single finite update. Graft and Adam moments and native clipping are common within each fork. Short forks use 64 on-policy responses capped at 256; the full fork uses 64 archived responses capped at 2048. Calibration and diagnostic fixed-prefix panels each have 32 distinct questions. The current long panel columns use 16 questions.

|Candidate|10→11 short calibration|25→26 short calibration|25→26 long current primary|Long primary minus Graft [95% paired CI]|
|---|---:|---:|---:|---:|
|graft|0.0128379|0.0046140|0.0031367|+0.0000000 [+0.0000000, +0.0000000]|
|adam|0.0075042|0.0031425|0.0022195|-0.0009171 [-0.0012932, -0.0005590]|
|fixed|0.0129564|0.0047441|0.0032490|+0.0001123 [+0.0000623, +0.0001635]|
|innovation|0.0102142|0.0029715|0.0024534|-0.0006833 [-0.0008808, -0.0004945]|
|tempered|0.0120680|0.0041610|0.0029523|-0.0001843 [-0.0002439, -0.0001270]|
|time_plus|0.0128584|0.0046843|0.0031641|+0.0000275 [-0.0000016, +0.0000572]|
|time_minus|0.0127221|0.0045070|0.0030850|-0.0000517 [-0.0000834, -0.0000224]|
|mass_plus|0.0129328|0.0046676|0.0031670|+0.0000304 [+0.0000110, +0.0000498]|
|mass_minus|0.0126459|0.0045238|0.0030818|-0.0000548 [-0.0000798, -0.0000304]|
|alignment_plus|0.0126233|0.0045203|0.0030862|-0.0000505 [-0.0000710, -0.0000298]|
|alignment_minus|0.0129566|0.0046709|0.0031623|+0.0000256 [+0.0000091, +0.0000409]|
|combined|0.0121504|0.0041992|0.0029761|-0.0001605 [-0.0002304, -0.0000950]|

|Candidate|10 short diagnostic Δ|25 short diagnostic Δ|26 long diagnostic Δ|Advances|
|---|---:|---:|---:|---|
|innovation|-0.0025130 [-0.0033337, -0.0020010]|-0.0015984 [-0.0019128, -0.0013062]|-0.0007811 [-0.0009587, -0.0006183]|False|
|tempered|-0.0006411 [-0.0007088, -0.0005720]|-0.0004506 [-0.0005379, -0.0003701]|-0.0002119 [-0.0002633, -0.0001647]|False|
|time_plus|+0.0000399 [+0.0000185, +0.0000666]|+0.0000521 [+0.0000360, +0.0000674]|+0.0000450 [+0.0000343, +0.0000553]|False|
|time_minus|-0.0001235 [-0.0001532, -0.0000976]|-0.0000796 [-0.0000967, -0.0000620]|-0.0000601 [-0.0000717, -0.0000484]|False|
|mass_plus|+0.0001016 [+0.0000802, +0.0001251]|+0.0000419 [+0.0000256, +0.0000600]|+0.0000124 [-0.0000027, +0.0000293]|False|
|mass_minus|-0.0001873 [-0.0002158, -0.0001609]|-0.0000693 [-0.0000920, -0.0000490]|-0.0000272 [-0.0000483, -0.0000086]|False|
|alignment_plus|-0.0001906 [-0.0002132, -0.0001694]|-0.0000682 [-0.0000896, -0.0000489]|-0.0000349 [-0.0000571, -0.0000157]|False|
|alignment_minus|+0.0001070 [+0.0000878, +0.0001268]|+0.0000405 [+0.0000255, +0.0000575]|+0.0000198 [+0.0000042, +0.0000377]|False|
|combined|-0.0005477 [-0.0006224, -0.0004666]|-0.0004247 [-0.0005135, -0.0003436]|-0.0002077 [-0.0002631, -0.0001590]|False|

|Original native step|Mass forward minus Graft|Mass reverse minus Graft|Alignment forward minus Graft|Alignment reverse minus Graft|
|---|---:|---:|---:|---:|
|1|+0.0000880|-0.0001692|-0.0001651|+0.0000824|
|5|+0.0001556|-0.0002153|-0.0001766|+0.0001190|
|10|+0.0000855|-0.0001638|-0.0001268|+0.0000491|
|25|-0.0000133|+0.0000048|-0.0000109|+0.0000020|
|50|+0.0000292|-0.0000289|-0.0000289|+0.0000290|

Passing candidates: [].
Intervals are percentile bootstrap over questions with seed 42, conditional on each particular batch, trajectory and rule, without multiplicity correction. The short forks share prompts, and the long current prefixes and fixed calibration use the same question identities. No benchmark inference is made from these objectives. All pairwise comparisons against Graft, fixed fusion and mirrored transfers are in results.json.

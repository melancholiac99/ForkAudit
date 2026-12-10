# Output-head input geometry

Head-only finite adaptive update, same frozen backbone. Differences below are complete A objective gains at the reference Grafting KL on held questions.

|State|Rule|Step length / Graft|A/C error multiplier|Difference at matched KL|95% paired interval|
|---|---|---:|---:|---:|---|
|1|full|13.28896|2.07403|None|None|
|1|diag|6.92311|1.24989|None|None|
|1|cap3|1.21456|1.23662|0.00028055064678660525|[0.00019230882232007312, 0.0003664332619720687]|
|1|cap3 exact KL check| | |+0.00028042354| |
|26|full|13.59470|1.53872|None|None|
|26|diag|6.32302|1.10149|None|None|
|26|cap3|1.22536|1.04597|4.234127983766345e-05|[-3.7813305665463784e-06, 8.637997978608098e-05]|
|26|cap3 exact KL check| | |+4.2374142e-05| |

Within a single head the length-matched Grafting controls lie exactly on the same continuous ray as Grafting. Their apparent matched-KL differences quantify grid interpolation error. Treat differences comparable with this control as unresolved. The A/C stress test uses the shared 4096-position subset; the treatment uses the native full-donor moments. Intervals condition on the selected head, donor sample, checkpoints and prefixes.

# Crossed output-head interventions

Each pair shares the same frozen student and the same full-vocabulary Grafting KL. Intervals pair-resample the 32 questions with local KL recalibration. Cross-stage transplants keep the parameter coordinates fixed.

|Step|Panel|Difference|Finite gain difference [95% interval]|Zero-dose slope / Fisher RMS, difference|
|---|---|---|---|---|
|1|original|full - moment|+0.00116981 [+0.00079675, +0.00155114]|+0.111538|
|1|original|swapped Gram - native Gram|-0.00053022 [-0.00077503, -0.00029691]|-0.049769|
|1|original|transplant full - transplant raw|+0.00161900 [+0.00107731, +0.00216609]|+0.171712|
|1|independent|full - moment|+0.00151836 [+0.00103339, +0.00204196]|+0.130658|
|1|independent|swapped Gram - native Gram|-0.00079011 [-0.00107311, -0.00050736]|-0.066883|
|1|independent|transplant full - transplant raw|+0.00145858 [+0.00087358, +0.00207452]|+0.147946|
|26|original|full - moment|+0.00008924 [-0.00002110, +0.00020065]|+0.020086|
|26|original|swapped Gram - native Gram|+0.00002465 [+0.00000820, +0.00004281]|+0.005528|
|26|original|transplant full - transplant raw|+0.00023990 [+0.00016833, +0.00030871]|+0.055741|
|26|original|current full - current raw|+0.00058920 [+0.00046246, +0.00073667]|+0.137453|
|26|original|current full - moment full|+0.00032826 [+0.00024064, +0.00042864]|+0.077424|
|26|original|geometry by drive interaction|+0.00049996 [+0.00040991, +0.00059685]|+0.117367|
|26|independent|full - moment|+0.00001913 [-0.00006378, +0.00010908]|+0.004267|
|26|independent|swapped Gram - native Gram|+0.00001653 [-0.00000079, +0.00003418]|+0.003611|
|26|independent|transplant full - transplant raw|+0.00016813 [+0.00010789, +0.00022903]|+0.037590|
|26|independent|current full - current raw|+0.00048162 [+0.00036334, +0.00061345]|+0.108188|
|26|independent|current full - moment full|+0.00035319 [+0.00023862, +0.00047783]|+0.079346|
|26|independent|geometry by drive interaction|+0.00046248 [+0.00036423, +0.00056899]|+0.103921|

Both panels show a strong positive interaction between using the current gradient and using Full Gram at step 26. This intervention changes the drive while holding the input Gram, model, questions and policy KL fixed. Full Gram on the fresh gradient also beats Full Gram on the optimizer moment. Swapping in the Base Gram while keeping the step-26 moment does not recover the Base-sized gain. Positive geometry gain on the transplanted Base drive still leaves its absolute step-26 gain negative. All comparisons are post-hoc and share a single Grafting trajectory. They do not establish a Full Gram own-trajectory slowdown or recommend deleting momentum in training.

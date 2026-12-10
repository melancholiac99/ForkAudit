# Temporal aggregation on the Full Gram trajectory

At step 26 the history of teacher gradients improved the held-out native A objective at matched output-head KL. Holding the current Gram fixed and replacing the current gradient by its historical momentum increased gain by 0.0003043 (paired 95% interval 0.0001714 to 0.0004693). Synchronizing the Gram weights did not establish an advantage over the deployed EMA on this step.

| Step 26 head update | Native A gain |
|---|---:|
| Grafting head reference | 0.00027339 |
| Current gradient, current Gram | 0.00048890 |
| Historical momentum, current Gram | 0.00079319 |
| Filter each batch then average | 0.00077648 |
| Jointly average gradient and Gram | 0.00077742 |
| Deployed Full Gram rule | 0.00077912 |

| Paired contrast, step 26 | Difference | Pointwise 95% interval |
|---|---:|---:|
| Joint minus filter then average | +0.00000094 | [−0.00001263, +0.00001578] |
| Joint minus deployed | −0.00000170 | [−0.00000415, +0.00000047] |
| Correct historical pairing minus mean of two cyclic shifts | +0.00000512 | [−0.00000457, +0.00001291] |

The replay freezes the pre-update model from step 25 and varies the output head only. All eight directions matched the same mean full-vocabulary forward KL (0.0000229744) on 32 fixed diagnostic questions. The deployed direction uses the actual stored inverse. The two cyclic shifts change only the historical gradient–Gram pairing. The intervals cover variation across these questions conditional on this training run. Intervals spanning zero leave the direction of the difference unresolved.

The adjacent JSON files preserve all eight arms and per-question observations at steps 6, 11 and 26. Run `python verify.py` with NumPy to check the question IDs, mean gains, KL targets and all stored contrasts. It recomputes the paired percentile intervals with 10,000 question resamples, seed 42, and the original first-order KL scale adjustment. The additional joint-minus-deployed comparison is descriptive. The parent directory contains the replay and prospective decisions. The four-checkpoint learning curves are archived separately under `input_geometry/onpolicy/learning_curve`.

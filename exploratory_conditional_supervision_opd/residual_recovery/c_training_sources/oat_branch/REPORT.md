# Cross-student source intervention on the R1 first batch

The R1-selected 665 comparisons all aligned across native templates (63 prompts, 319 target positions); 129,768 out of 129,979 donor positions qualified. A fresh FP32 C reconstruction used each student's highest 16 ordinary IDs and full-vocabulary normalization. Historical native R1 had 226 self-positive and 373 trajectory-positive comparisons; this replay yielded 231 and 372. Individual targets and supports are provided in responses.npz.

| Analysis | Pairs | R1 self / trajectory positive | Oat self / trajectory positive | Paired R1 minus Oat difference in trajectory-minus-self teacher-oriented margin |
|---|---:|---:|---:|---:|
| All historical R1-selected pairs | 665 | 34.74% / 55.94% | 50.98% / 56.99% | +0.1420 [0.0932, 0.1951] |
| Both students meet local reversal criteria | 31 | 29.03% / 58.06% | 16.13% / 54.84% | −0.1042 [−0.2936, 0.0764] |
| Both actual self-only updates negative | 219 | 0% / 44.29% | 0% / 47.95% | −0.0561 [−0.1121, −0.0024] |
| Both criteria together | 17 | 0% / 41.18% | 0% / 41.18% | −0.1726 [−0.4077, 0.0330] |

On the full R1-selected panel, R1 gains more from adding trajectory supervision, yet Oat starts much higher. Both candidates occur in Oat's ordinary Top-16 in only 468 comparisons. Of 665 comparisons, 576 satisfy the preregistered local sign/force/probability test on the replayed R1, 35 on Oat, only 31 on both. On the 219 comparisons where actual self-only updates both pointed in the wrong direction, Oat minus R1 correction frequency is +3.65 pp (paired 95% interval −8.09 to +15.25 pp). The stricter joint subset is small. Overall the data do not establish reduced compensation on the Oat branch. They do show large differences in which errors each student makes. Common eligibility does not exactly match gap and force. These results condition on one R1-generated source batch, changing student and template together. They do not identify a latent representation mechanism.

One reset AdamW step per counterfactual. No training or downstream accuracy measurement. Intervals condition on observed prompts. See results.json for full-batch readouts and responses.npz for paired outcomes.

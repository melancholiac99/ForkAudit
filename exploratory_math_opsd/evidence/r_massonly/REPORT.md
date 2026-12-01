# R-MassOnly@100

Training completed all 100 updates. Natural ending rates for successive 800-rollout windows were 58.50%, 63.88%, 91.25%, and 61.13%. The researcher requested an additional semantic screen after the full AIME24 evaluation had begun. The formal evaluation was interrupted before an endpoint score was available.

## Eight thinking-mode trajectories

Eight different AIME24 problems were sampled without replacement in original parquet order using Python RNG seed 1001. One rollout per question used the verified @100 adapter, thinking template, temperature 1, top-p .95, seed 1001 and a 38,912-token cap. The screen was stopped once clear output corruption appeared. Two responses naturally ended; six stored prefixes extend to 8,832 tokens. Neither completed response was selected by its score.

| Zero-based row | Observed behavior |
|---:|---|
| 1 | Uses side lengths to solve coordinates, then constructs the tangent and secant equations. |
| 2 | Repeatedly reinterprets the condition for rotating blue vertices onto red positions; confuses the original color sets. |
| 6 | Repeats the meaning of a common enclosing radius, then finds a feasible box (2, 2, 23/4) satisfying both constraints. |
| 12 | Correctly reduces the real part to 324 cos θ − 432 sin θ and computes 540. The final explanation degenerates into unrelated fragments including “efficient Ken using uncrossed ster Drifthuh”. Natural end at 8,453 tokens, boxed 540. |
| 17 | Uses symmetric polynomials and tests feasible integer triples; verifies candidates but repeatedly restarts the counting argument. |
| 24 | Converts logarithms to linear equations. The formal conclusion mixes unrelated fragments including “MatSnackBar editors” and “toolkit of внимательных pinterest” before boxing 33. Natural end at 8,585 tokens. |
| 25 | Identifies opposite sides as parallel and considers similar triangles, then repeatedly guesses a side length. |
| 27 | Derives place-value congruences modulo 7 and tests candidates. |

Both observed completed answers show clear semantic corruption after the closing think tag. A boxed answer or a natural EOS would miss this failure. In both cases the signal is the loss of sentence meaning and connection to the derivation. Multilingual words alone would not establish corruption. The six unfinished prefixes had not reached the final-answer stage. The screen establishes the presence of the failure; it cannot estimate its prevalence or the model's accuracy. Decision: stop MassOnly AIME24. Full prompts, sample text, lengths, adapter hashes and completion flags are in semantic8.jsonl.gz.

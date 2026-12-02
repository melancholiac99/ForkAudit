# Expanded AIME24 crossed continuation — R@100 interim results

Two independent continuations per model and prefix. Token distances start at the 16,384-token cut.

| Source | Model | First hits / 200 | Correct / 200 | Mean remaining | Mean distance among hits | Missing | Capped |
|---|---|---:|---:|---:|---:|---:|---:|
| R@100 | R@100 | 56 | 55 | 9177.1 | 5386.9 | 5 | 6 |
| R-extension@200 | R@100 | 36 | 35 | 9714.5 | 7778.7 | 4 | 4 |


All 400 R@100 continuations are accounted for. The two rows condition on different prefix sources. Cross-model comparisons will follow when the other models finish. Reconstruct the original prefix manifest with `gzip -dc prefixes.json.part*.gz > prefixes.json`; its SHA-256 is recorded in r100_results.json.

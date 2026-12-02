# Expanded AIME24 crossed continuation

Two independent continuations per model and prefix. Token distances start at the 16,384-token cut.

| Source | Model | First hits / 200 | Correct / 200 | Mean remaining | Mean distance among hits | Missing | Capped |
|---|---|---:|---:|---:|---:|---:|---:|
| R@100 | R@100 | 56 | 55 | 9177.1 | 5386.9 | 5 | 6 |
| R@100 | R-extension@200 | 66 | 63 | 9349.4 | 6730.9 | 0 | 5 |
| R@100 | R-noclip@100 | 60 | 57 | 7434.3 | 4328.5 | 2 | 2 |
| R-extension@200 | R@100 | 36 | 35 | 9714.5 | 7778.7 | 4 | 4 |
| R-extension@200 | R-extension@200 | 36 | 34 | 9712.3 | 6731.4 | 2 | 4 |
| R-extension@200 | R-noclip@100 | 40 | 39 | 8064.4 | 5843.6 | 0 | 0 |

Eligible prefixes selected from 25/30 questions, including 23 shared across sources. Comparative intervals below weight shared questions equally and sources equally within question. Each prefix contributes both samples.

- hit: R@100 minus R-extension@200, -2.41 pp (95% question interval -4.67 to -0.13).
- hit: R@100 minus R-noclip@100, -2.59 pp (95% question interval -7.59 to +1.74).
- correct: R@100 minus R-extension@200, -1.76 pp (95% question interval -3.91 to +0.45).
- correct: R@100 minus R-noclip@100, -2.10 pp (95% question interval -7.30 to +2.55).

## Paired disagreements

Each count is for a shared prefix and seed. Columns count outcomes in opposite directions. The intervals above resample whole questions.

| Endpoint and comparison | Prefix source | R@100 only | Comparator only |
|---|---|---:|---:|
| hit: R@100 minus R-extension@200 | R@100 | 9 | 19 |
| hit: R@100 minus R-extension@200 | R-extension@200 | 9 | 9 |
| hit: R@100 minus R-noclip@100 | R@100 | 9 | 13 |
| hit: R@100 minus R-noclip@100 | R-extension@200 | 9 | 13 |
| correct: R@100 minus R-extension@200 | R@100 | 10 | 18 |
| correct: R@100 minus R-extension@200 | R-extension@200 | 9 | 8 |
| correct: R@100 minus R-noclip@100 | R@100 | 10 | 12 |
| correct: R@100 minus R-noclip@100 | R-extension@200 | 9 | 13 |

Two matched examples show correction of a counting multiplicity and a failure in final arithmetic. [Case review](DISCORDANT_CASES.md)

[Interpretation of the expanded study](INTERPRETATION.md)

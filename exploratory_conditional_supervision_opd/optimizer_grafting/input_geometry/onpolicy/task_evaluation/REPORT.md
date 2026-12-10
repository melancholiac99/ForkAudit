# Full Gram output-head task evaluation

Step 50 of the two-GPU on-policy run. The output head uses Full Gram calibration and the other tensors use first-generation Grafting. Each benchmark uses four logical shards.

| Task | Correct / responses | Accuracy |
|---|---:|---:|
| AIME24 | 146 / 360 | 40.56% |
| AIME25 | 92 / 360 | 25.56% |
| AIME macro | Equal weight per year | 33.06% |

MATH500 was stopped by request before any shard receipt was completed.

First-generation Grafting recorded 35.83% AIME macro. The Full Gram difference is −2.78 percentage points for these single training runs. This archive contains all completed per-question counts and verified shard receipts. Run `python archive.py` on the experiment server to reproduce the archive.

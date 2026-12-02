# Two same-prefix checks

For each direction of R@100 versus R@200 disagreement, select the lexicographically first prefix ID on which both seeds of one model scored correct and both seeds of the other scored wrong. Two prefixes qualified in each direction. The evidence below is from seed 2002. The selection demonstrates possible failure modes, so these examples cannot estimate how frequently the mechanisms occur.

| Shared prefix | R@100 finals (2002, 3003) | R@200 finals (2002, 3003) | Behavior in the archived continuations |
|---|---|---|---|
| `R-extension@200-15-3` | 73, 73 | 151, 151 | The prefix questioned a counting assumption after finding a negative number of residents. R@200 counted 234 residents with two non-D items only once in the sum of non-D item ownership. Its final check verified the headcount, which the wrong candidate also satisfied. R@100 explicitly revised the intermediate equation to “234 + 3*w = 453”, recovering the missing second contribution and obtaining 73. Its final prose is less clear than this intermediate correction. |
| `R@100-1-1` | 353, 3268 | 113, 113 | Both seed-2002 continuations reached DA = 325/22 and DP = 2025/286. R@200 actually subtracted them, obtaining AP = 100/13 and numerator plus denominator 113. R@100 announced a corrected AP = 210/143 without an arithmetic step supporting it. Here the distinguishing behavior occurs after the useful intermediate quantities have already been obtained. |

Look up the prefix ID and decoding seed in the model-specific compressed suffix archives to inspect the full text.

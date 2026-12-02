# AIME24 long-prefix crossed continuation

R@100 solved 4/24 fixed prefixes, R@200 solved 5/24, and Noclip@100 solved 2/24. The ordering of the two R checkpoints reversed across prefix sources. This pilot gives no consistent evidence of degraded continuation ability at step 200. The two additional R@100 successes over Noclip both came from R@100 prefixes. The data provide limited evidence for a Clip advantage on these particular states.

## Six cells

The 24 prefixes cover the same 12 questions in both sources. Each cell contains one continuation per prefix. All 72 ended naturally with a submitted answer. In every trajectory the indicator of an observable correct candidate agreed with final correctness. Distances below count generated tokens after the 16,384-token cut, among hits only.

| Prefix source | Continuing model | First hit | Final correct | Mean remaining tokens | Individual first-hit distances |
|---|---|---:|---:|---:|---|
| R@100 | R@100 | 3/12 | 3/12 | 9,286 | 4,723 / 962 / 10,218 |
| R@100 | R@200 | 2/12 | 2/12 | 9,300 | 868 / 12,751 |
| R@100 | Noclip | 1/12 | 1/12 | 7,029 | 795 |
| R@200 | R@100 | 1/12 | 1/12 | 8,267 | 2,191 |
| R@200 | R@200 | 3/12 | 3/12 | 7,585 | 4,494 / 2,372 / 502 |
| R@200 | Noclip | 1/12 | 1/12 | 6,467 | 163 |

Paired R@100-only versus R@200-only successes were 2 versus 1 on R@100 prefixes and 0 versus 2 on R@200 prefixes. Against Noclip the corresponding counts were 2 versus 0 and 0 versus 0. These counts apply separately to both first hits and final answers. No observed correct hit was lost at final submission.

## Review of all five discordant prefixes

The IDs below locate the exact shared text in prefixes.json and the three suffixes in the compressed archives. The quoted or described steps are in the final derivations unless otherwise indicated.

- **05-R@100, ordered triples.** The prefix pursued a quadratic with an erroneous product formula. R@100 recovered the family (k,100,200−k), counted 99 interior unordered cases with six permutations each, six permutations at the endpoint, and one all-equal triple, obtaining 601. The family is exhaustive because the original equations imply (a−100)(b−100)(c−100)=0. R@200 also found the family but allowed k up to 299, admitting negative components. Noclip stopped its count at k=20 without justification. This is the clearest behavioral difference, enforcing the original domain after finding the parameterization.
- **00-R@100, triangle side product.** R@100 returned 468 but its final verification includes “a = a” followed by “Contradiction!” and then reasserts the product. R@200 asserted multiple checks for 480. Noclip replaced its irrational result with 338 because it expected an integer. The correct submission alone gives weak evidence of a sound repair.
- **11-R@100, rectangles.** The prefix had derived an irrational candidate. R@100 retained it. R@200 scored by rounding approximately 103.9 to 104, explicitly appealing to competition conventions. Noclip switched to 30. The R@200 score documents a correct submission with an invalid rounding justification.
- **00-R-extension@200, same triangle, different prefix.** R@200 obtained 468 by substituting 117/169 for the sine product, with the critical step described as “we eventually solve.” R@100 retained a sine product −372+84√22, which exceeds one. Noclip invoked an unsupported identity to give 240. The two sources reverse the winning R checkpoint on this very question. The winning final explanation leaves the critical identity unsupported.
- **03-R-extension@200, hexagon.** R@200 used the reciprocal sum of the outer triangle's side lengths to obtain 80. Its purported verification also asserts s=s/3, so the numerical success includes invalid verification. Noclip used the harmonic mean, introducing a factor of three and obtaining 240. R@100 equated a hexagon side to the outer side 300 without establishing the equality.

Across these cases, checking a domain constraint distinguished one genuine recovery. Unsupported identities, rounding, and circular verification also produced correct-looking endings. These five selected disagreements do not estimate the prevalence of these behaviors.

## Interpretation and provenance

The two models each did better on prefixes from their own checkpoint. Each cell contains only twelve sampled paths, with one draw per continuing model. Prefix-source comparisons are also conditioned on survival and absence of a detected correct answer at the cut. Neither a general loss of continuation skill nor poorer early states at step 200 is established. The pilot does not justify a new training method.

The historical archives contained text without original generated token IDs. All three models, including each source model's self-control, therefore received the same reconstructed token sequence for each prefix. The original assistant thinking history was continued directly. The suffix limit was 22,528 tokens. Selection, generation and scoring are in evaluate.py and analyze.py. The individual scores, paired discordances and archive checksums are in results.json. Each suffix record includes its input fingerprint, adapter hash, sampled IDs, text and stop reason.

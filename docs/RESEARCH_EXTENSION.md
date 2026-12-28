# Research extension: scope, visual grounding and fresh-question validation

This supplement does not replace the original 12-development/40-evaluation study or its negative results.

## Motivation and controls

The original Config D visually reranked a text-derived 20-page candidate pool. Its held-out page Recall@3 was 70%, answer accuracy 10/30, and diagram accuracy 0/10 despite 9/10 diagram page hits. A raw cross-encoder relevance logit threshold selected on 12 development questions transferred poorly; a logit is not a calibrated probability.

The extension uses ColSmol-256M MaxSim over all 239 pages; reciprocal rank fusion with the existing cross-encoder list; and explicit component filtering from a part identifier present in the query. The automatic region selection uses figure-caption token overlap, figure numbers, and page-layout heuristics. It does not use target answers or gold coordinates. It replaces one retrieved page image with a heuristic crop while retaining the same page text. Model, prompt, generation parameters, and original extension rule hashes were checked before the fresh challenge.

Results on the previously inspected 40 items are post-hoc exploratory, not a second held-out test. The component-scoped retrieval hit 27/30 gold pages at rank 3 (90%) compared with original D 21/30 (70%). Scoped full-page QA was 12/30; adding automatic crops increased this to 13/30 (one additional diagram answer). Both rejected 8/10 unanswerable queries. The original D rejected 5/10. Oracle diagnostics on the old evaluation set intentionally supplied gold evidence: tables 4/10 text-only, 3/10 full-page image; diagrams 0/10 text, 0/10 full-page image, 2/10 gold crop. These diagnostics are not deployable configurations.

## Fresh challenge

32 newly constructed, SHA-256-locked questions on the same 10 PDFs: eight text, eight table, eight diagram, eight unanswerable. Four of the eight negatives explicitly name absent components; four refer to unsupported properties of in-corpus components. No new model parameters were fitted or inference rules selected from these challenge outputs. However, the challenge was authored with AI assistance after inspecting earlier failures and is not a pre-registered external or cross-corpus test. The references and judgments were AI-assisted and not independently human-verified.

| Retrieval | R@1 | R@3 | R@20 |
|---|---:|---:|---:|
| Dense | 5/24 | 15/24 | 20/24 |
| BM25 | 12/24 | 15/24 | 23/24 |
| Hybrid | 13/24 | 17/24 | 22/24 |
| Reranked | 12/24 | 18/24 | 22/24 |
| Original D | 15/24 | 18/24 | 22/24 |
| Global visual only | 11/24 | 18/24 | 24/24 |
| Global visual fusion | 14/24 | 17/24 | 24/24 |
| Component-scoped fusion | 15/24 | 22/24 | 24/24 |

R@k is the proportion of answerable questions for which at least one canonical gold page appears in the first k distinct pages. Global visual retrieval alone does not improve R@3 beyond original D. Part-specific document routing is essential to the observed gain; there is no separate component-filter-only baseline, so the gain cannot be attributed to visual indexing alone.

| Generation arm | Text /8 | Table /8 | Diagram /8 | Answer /24 | Reject /8 | Task /32 |
|---|---:|---:|---:|---:|---:|---:|
| Original D, full page | 6 | 4 | 2 | 12 | 2 | 14 |
| Original D, auto region | 6 | 4 | 2 | 12 | 2 | 14 |
| Scoped, full page | 4 | 5 | 2 | 11 | 7 | 18 |
| Scoped, auto region | 4 | 5 | 3 | 12 | 7 | 19 |

Original D full-page selective risk = 7/19 (36.84%); coverage = 19/32 (59.38%). Scoped auto-region risk = 3/15 (20.00%); coverage = 15/32 (46.88%). Risk counts incorrect accepted answers, including unsupported responses; correct rejections do not count as accepted. No threshold was fitted on the challenge; these are single operating points, not probability calibration. Four of seven scoped rejections were deterministic absent-component decisions; the scoped system rejected 3/4 of the in-corpus negatives compared with 1/4 in original D.

Canonical page citation correctness among all 24 answerable items was 7/24 vs 10/24. Joint correct answer plus gold page was 7/24 vs 9/24. Neither metric verifies that the quoted evidence entails an answer. For example, the FIFO_SAMPLES reset value is supported by p33 but the locked question specifies the summary table on p25: correct answer, noncanonical citation. Conversely, X-T05 produces the correct 0x0D byte while citing a page without the command. The system must not claim verified region localization; crop selection and model output boxes are distinct.

## Paired inference and limitations

- R@3: +4/24, improved four queries and worsened none; exact McNemar p=0.125.
- Answer accuracy: +0/24, two gains and two losses; exact p=1.
- Task accuracy: +5/32 (15.625 percentage points), eight gains and three losses; exact p=0.2265625.
- Scoped crop vs scoped full: +1/24, p=1; only one net changed answer judgment.

See paired_comparisons.csv for category-stratified paired percentile bootstrap intervals (10,000 resamples, seed 42). Questions from the same document may be dependent; these are descriptive intervals with no document clustering or multiple-testing correction. The small sample and exploratory comparisons preclude strong significance claims.

Failure example X-D04: the gold histogram was retrieved in both arms. Full-page model abstained; auto region generated 13 µA, accepted within the pre-set inclusive ±1 µA band around 12 µA. This is not an exact reading. X-U08 falsely reported 240 ms from the temperature conversion discussion as an I2C clock-stretching interval of an SPI device. Nine scoped-auto answerable questions still abstained despite a canonical gold page in the evidence; two gave wrong answers despite a gold page. The remaining core bottleneck is reading/comprehending retrieved evidence, not simply finding pages.

## Reproduce metrics

Run from repository root: `python scripts/evaluate_challenge.py`. It needs only standard-library Python and the included frozen review labels, challenge benchmark and raw rankings/predictions. It validates hashes, all 128 prediction keys and stored relevance ranks before writing tables. The human author should review the labels against the PDFs and report any corrections as a new reviewed version with reason and provenance; do not silently modify the locked run.

The package includes the raw oracle, exploratory and fresh challenge outputs. Preserve the original experimental artifacts, the original and revised benchmarks, all source scripts (including the oracle and challenge inference scripts already used), and pinned model revisions. Results alone do not reproduce GPU inference without those source files, page images and model weights.

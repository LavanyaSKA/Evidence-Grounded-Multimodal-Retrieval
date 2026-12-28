# Evidence-Grounded Multimodal Retrieval and Selective Abstention on Technical Datasheets

## Abstract

This empirical study evaluates page-level retrieval and evidence-grounded question answering over 239 pages from ten Analog Devices sensor datasheets. The benchmark comprises 12 development and 40 held-out questions, evenly split across prose, table, diagram, and corpus-relative unanswerability. We compare dense search, sparse–dense reciprocal rank fusion, cross-encoder reranking, and visual late-interaction reranking, with a diagnostic controlling for visual input at generation time. Model revisions and benchmark hashes are preserved. On 30 answerable held-out questions, cross-encoder reranking achieved the highest Recall@3 (23/30), while visual reranking achieved the highest Recall@1 (17/30) and MRR@10 (0.6706). Visual reranking improved diagram Recall@3 from 7/10 to 9/10 but did not yield correct diagram answers with the selected 3B vision-language model. The development-selected raw-logit threshold showed weak held-out answerability discrimination (AUROC 0.5367), but when combined with prompt-based abstention it reduced the full multimodal system's observed selective error from 13/23 to 1/6 at the cost of coverage falling from 23/40 to 6/40. These results demonstrate that retrieval, answer generation, citation grounding, and abstention are distinct bottlenecks; better retrieval alone does not establish reliable technical answering.

## 1. Research questions

1. How do hybrid retrieval, cross-encoder reranking and visual late interaction change page-level ranking across prose, tables and diagrams?
2. Does adding page images improve answers when the evidence-page ranking and answering model are held fixed?
3. Can a development-selected relevance-logit threshold reliably reject unanswerable questions?
4. What failure modes remain when the correct evidence page is retrieved?

## 2. Corpus and benchmark

The frozen corpus contains 10 public sensor datasheets (ADXL335, ADXL337, ADXL377, ADXL326, ADXL345, ADXL362, ADT7410, ADT7420, ADT7310, ADT7320), 239 pages, and 1,082 overlapping approximately 192-token text chunks. PDF extraction and page rendering were performed with PyMuPDF at 150 DPI. Page IDs use one-based physical page numbers; document identity is retained at chunk and page level.

Benchmark v2 contains 12 dev items (3 per category) and 40 eval items (10 per category). Questions have references, acceptable gold pages, numeric tolerances where applicable, and approximate figure-level boxes for diagram questions. The benchmark was created through AI-assisted source review and visual inspection, not independent human annotation. V2 explicitly names the target component after ambiguity was noticed during v1 baseline development; the original benchmark and baseline were archived. No retrieval or abstention settings were selected using eval scores. Generation settings were locked before development answer generation and reused unchanged for eval.

Unanswerable items are corpus-relative: absent devices and unsupported interface/register requests are intentional difficult negatives, not universal claims that no real-world answer exists.

## 3. Controlled methodology

| Configuration | Retrieval | Answer evidence |
|---|---|---|
| A | MiniLM-L6-v2 dense chunk embeddings, FAISS inner product | Top 3 extracted page texts |
| B | Dense + BM25 ranks, equal reciprocal rank fusion (RRF, k=60) | Top 3 extracted page texts |
| C | B top-20 pages, MS MARCO MiniLM cross-encoder; max of up to two chunk logits per page | Top 3 extracted page texts |
| D-text | Same ranking as D; diagnostic control | Top 3 extracted page texts |
| D | C's fixed top-20 pages, ColSmol-256M image MaxSim and C rank fused by equal-weight RRF (k=60) | The same top 3 page texts plus their images |

BM25-only is an additional retrieval baseline. All answering uses Qwen2.5-VL-3B-Instruct with greedy decoding, 256 maximum generated tokens, locked model revision and common evidence-only JSON prompt. Page images use 256–1024 visual-token resolution bounds. Text is capped at 12,000 characters per page and truncation is logged. Identical ordered evidence, question and modality reuse deterministic outputs. The generation model ran in FP16 on a Colab T4. Model revisions and checksums are in configs. The main visual stage changes both ranking and input modality; D-text isolates image input by maintaining D's ranking.

**Reproducibility checks:** all 52 benchmark IDs and questions, locked protocol input hashes, page record hash, generation script hash, top-3 evidence IDs and C/D candidate membership were validated. All 260 answer predictions are present (60 dev and 200 eval). One held-out D output was invalid JSON and is counted as failure, not as a correct abstention.

## 4. Metrics and annotation protocol

- Retrieval Recall@k is the fraction of answerable queries with at least one acceptable gold page in the first k unique pages. MRR@10 uses the first gold rank, or zero if not found in the first 10.
- Strict answer accuracy is exact numerical correctness within the frozen absolute tolerance, or full semantic agreement with required reference facts. Incomplete answers receive no primary credit. A sensitivity analysis gives full credit to partial answers. A yes/no answer suffices where the question is yes/no. Units implicit in a question may be omitted from an otherwise correct numeric answer.
- The file `data/benchmark/answer_review.csv` contains all 94 non-abstained, valid answerable responses reviewed by a single AI-assisted reviewer, including the reference, decision, numeric value in reference units (if applicable), and rationale. This is an auditable, non-blinded review, not a claim of independent human grading. Numerical comparisons are independently checked by the evaluation script. Users should independently review these judgments before publication.
- Gold-page citation accuracy counts an emitted answer citing any acceptable reference page among retrieved pages; incorrect answer content can still have a correct page citation. The primary denominator is all answerable questions. The stricter joint metric requires both a correct answer and a gold-page citation. Quote verification checks the reported quote against normalized extracted text on the cited page; containment does not establish semantic entailment and can reject legitimate PDF formatting differences. Region IoU is assessed against approximate labeled boxes, with zero for missing/wrong-page/non-emitted evidence.
- Abstention is scored separately from answer correctness: correct rejection of an unanswerable query or emission of an answer on an answerable query. Invalid JSON is neither a successful answer nor a correct prompt abstention. Overall task accuracy credits correct answers and correct abstentions. Selective risk is the fraction of emitted answers that are wrong, including unsupported answers to unanswerable questions. Coverage is emitted answers divided by all 40 eval queries.
- Paired query-level bootstrap intervals (10,000 resamples, seed 42) and two-sided exact McNemar tests are descriptive, unadjusted for multiple comparisons. With 30 answerable queries and repeated questions from the same documents, they do not establish broad population-level significance.

## 5. Results

### 5.1 Held-out retrieval (30 answerable queries)

| Configuration | Recall@1 | Recall@3 | Recall@20 | MRR@10 |
|---|---:|---:|---:|---:|
| A dense | 46.67% | 70.00% | 90.00% | 0.6029 |
| BM25 only | 36.67% | 56.67% | 83.33% | 0.4781 |
| B hybrid | 36.67% | 66.67% | 93.33% | 0.5160 |
| C reranked | 46.67% | **76.67%** | 93.33% | 0.6364 |
| D multimodal | **56.67%** | 70.00% | 93.33% | **0.6706** |

BM25-only metrics come from the original saved comparison CSV (its per-query predictions were not included in the Colab export); A–D metrics were independently recomputed. B increased candidate coverage but lowered top-three recall relative to A. C recovered rank quality. D improved rank-one and reciprocal rank, but reduced top-three recall relative to C. C and D necessarily share Recall@20 because D reranks only C's candidate pool.

| Modality | A Recall@3 | B Recall@3 | C Recall@3 | D Recall@3 |
|---|---:|---:|---:|---:|
| Text | 80% | 90% | 90% | 80% |
| Table | 70% | 50% | 70% | 40% |
| Diagram | 60% | 60% | 70% | **90%** |

C→D Recall@1: +10 percentage points (five improved, two regressed; paired 95% bootstrap CI −6.7 to +26.7 pp, exact McNemar p=0.453). C→D Recall@3: −6.7 pp (two improved, four regressed; CI −23.3 to +10.0 pp, p=0.688). The observed differences are exploratory, not evidence of statistically established superiority.

Development Recall@3: A 55.56%, B 66.67%, C 88.89%, D 88.89%. Development has only nine answerable questions.

### 5.2 Held-out answer and citation accuracy

| Configuration | Text /10 | Table /10 | Diagram /10 | Strict answer /30 | Gold-page cited /30 | Correct + gold cited /30 |
|---|---:|---:|---:|---:|---:|---:|
| A | 9 | 2 | 0 | 11 (36.7%) | 8 (26.7%) | 7 (23.3%) |
| B | 9 | 3 | 0 | 12 (40.0%) | 13 (43.3%) | 11 (36.7%) |
| C | 7 | 1 | 0 | 8 (26.7%) | 10 (33.3%) | 7 (23.3%) |
| D-text | 7 | 1 | 0 | 8 (26.7%) | 8 (26.7%) | 6 (20.0%) |
| D | 8 | 2 | 0 | 10 (33.3%) | 11 (36.7%) | 6 (20.0%) |

The best strict answer and citation metrics belong to B, not D. C's better retrieval did not translate into better generation. Adding images with D's ranking fixed increased correct answers by 2/30 (3 improvements, 1 regression; paired CI −6.7 to +20.0 percentage points, p=0.625). Diagram accuracy remains zero in *every* configuration despite D retrieving a gold diagram page in 9/10 cases. This is a clear limitation of the selected visual answering system, not proof that multimodal models in general cannot interpret diagrams.

A, B, D-text strict scores are unchanged when partial responses are credited fully; C rises to 9/30 and D to 11/30. D produces correct answers with gold-page citations and matching evidence quotes in just 2/30 cases. A quote match establishes string containment only, not entailment. Correct answers with non-gold citations are separately flagged; the frozen gold-page annotations may not exhaust all supporting pages.

Visual region grounding was also weak: 22 of 25 syntactically valid held-out D boxes cover the entire page. Among the ten held-out diagram queries, only two emitted answers cited the gold page with boxes, both full-page boxes; mean IoU across all ten was 0.01861 and none achieved IoU ≥ 0.5. This is a measured localization failure, not a successful fine-grained grounding demonstration.

### 5.3 Selective prediction and abstention

The maximum raw C logit is used for C and D (same candidate pool). The threshold τ=5.724838 was selected on 12 dev queries by maximizing balanced answerability accuracy, with ties favoring coverage. It is not a probability calibration model.

| Gate-only decision | Development | Held-out |
|---|---:|---:|
| Answerable accepted | 4/9 | 7/30 |
| Unanswerable rejected | 3/3 | 8/10 |
| Balanced answerability accuracy | 72.22% | 51.67% |
| Coverage | 33.33% | 22.50% |
| AUROC (answerable positive) | 0.5556 | 0.5367 |
| Average precision (answerable prevalence 75%) | 0.8623 | 0.7871 |

The raw logits overlap substantially. Held-out mean logits are 4.4339 for answerable queries and 4.3074 for unanswerable queries. The dev-selected threshold transfers poorly as a standalone answerability classifier.

The operational gate combines the threshold with the model's own NOT_FOUND behavior. A low-score query is forcibly rejected; a high-score query still must emit a valid answer to be accepted. The risk-coverage sweep is descriptive on eval and does not select a new threshold.

| Configuration / policy | Emitted | Coverage | Unanswerable correctly rejected | Errors among emitted | Selective risk | Overall task accuracy |
|---|---:|---:|---:|---:|---:|---:|
| C prompt only | 17/40 | 42.5% | 6/10 | 9/17 | 52.94% | 14/40 |
| C frozen gate + prompt | 8/40 | 20.0% | 9/10 | 3/8 | 37.50% | 14/40 |
| D prompt only | 23/40 | 57.5% | 5/10 | 13/23 | 56.52% | 15/40 |
| D frozen gate + prompt | 6/40 | 15.0% | 9/10 | 1/6 | 16.67% | 14/40 |

The observed D risk reduction is large but achieved on only six accepted examples; it comes with a substantial loss of useful coverage and does not improve overall task accuracy. No guaranteed reliability or calibrated probability is claimed.

### 5.4 Failure taxonomy

Every query/configuration has a primary diagnostic category in `per_query_evaluation.csv`. Categories are prioritized to avoid counting one failure repeatedly: malformed output; entity mismatch or unsupported answer on unanswerables; correct answer with citation mismatch; missing candidate/gold top-3 evidence; false abstention despite gold evidence; entity mismatch; incomplete answer; modality-specific wrong answer. The categories are observable symptoms and cannot uniquely identify the model's internal cause. OCR failure is not asserted without evidence; most pages contain extractable embedded text.

D's 40 held-out cases include 11 successes under the joint correct-answer/gold-page or correct-rejection definition, 2 candidate-pool misses, 6 top-three misses, 7 false abstentions despite a gold page in the top three, 4 entity/code mismatches, 4 correct-answer citation mismatches, 2 table-value/condition errors, 2 visual interpretation errors, 1 incomplete answer, and 1 malformed output.

Representative cases for side-by-side page overlays:

- E-D03: ADXL377 frequency response; correct page retrieved/cited, model selects Z-axis instead of X/Y-axis response and supplies a full-page box.
- E-D05: ADXL345 block diagram; correct gold page, model gives ADC instead of digital filter.
- E-D06: ADXL362 block diagram; missing gold from the 20-page pool, answer cites a different component (ADXL377).
- E-D07: ADT7410 shutdown-current graph; model abstains even though it identifies the gold page.
- E-B01: ADXL335 specification table; model gives typical 1.5 V rather than specified maximum 1.8 V.

The evaluator generates these overlays from the original local page images. Gold boxes are approximate figure-level boxes, not pixel-accurate ground truth.

## 6. Limitations and next steps

- Small, single-manufacturer corpus; ten documents are closely related, and question-level observations are not independent across documents. External-corpus generalization remains untested.
- AI-assisted benchmark annotation and single AI-assisted answer review are not independent human evaluation. Have a second reviewer check the 94 reviewed responses and ambiguous gold references before making stronger claims.
- Full-page rendering and 1024 visual-token cap can obscure dense tables and small diagrams. Test region cropping, layout-aware table extraction and higher-resolution page tiles using a *new* development/evaluation split; do not tune on the reported eval set.
- D cannot rescue pages missing from C's top-20 pool; global visual retrieval is a separate future ablation.
- Raw cross-encoder relevance logits are not answerability probabilities. A larger calibration set, component-aware evidence validation, and a trained probability calibrator or retrieval-augmented confidence estimator are reasonable follow-ups.
- CPU and Colab GPU timing measurements are not equivalent end-to-end latency comparisons; D measures visual reranking with cached C candidates, and generation timing excludes some preprocessing. Cache-reused records are marked.
- Results are exploratory and not a deployable engineering or safety-critical answer system.

## 7. Conclusion

The study demonstrates a controlled retrieval–generation gap: stronger visual ranking can retrieve the right engineering diagram without enabling the answering model to understand it. Selective prediction based on a frozen relevance threshold can reduce observed errors among accepted responses, but sacrificing most coverage is not evidence of robust answerability calibration. The most defensible contribution is the reproducible ablation, explicit separation of retrieval/answer/citation outcomes, diagnostic modality control, and quantified limitations—not a claim of high-performing multimodal QA.

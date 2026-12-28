# Reproduce the final evaluation (Windows PowerShell)

1. Extract `final_experiment_results.zip` from Colab into the local project root. It contains the model predictions and answer script.
2. Extract `final_evaluation_package.zip` into the same root.
3. Check that the original `data/benchmark/dev_set.json`, `eval_set.json`, `benchmark_manifest.json`, `data/processed/page_records.jsonl`, `configs/heldout_protocol.json`, and page PNGs are present. The package intentionally does not duplicate the 239 page images or the original PDFs.
4. Run:

```powershell
& ".\.venv\Scripts\python.exe" ".\scripts\evaluate_study.py"
```

The script requires only NumPy, pandas, scikit-learn, matplotlib and Pillow. No GPU, network, model or API is needed. It independently verifies benchmark and protocol hashes, prediction identity, top-three evidence and all manually recorded numeric grades before writing results.

Outputs:
- `results/tables/final/per_query_evaluation.csv`: 260 answer records with correctness, citation, gate, taxonomy and raw evidence.
- `results/tables/final/retrieval_verified.csv`: recomputed A–D retrieval metrics.
- `results/tables/final/answer_accuracy.csv`: strict and full-partial-credit sensitivity results, by category and split.
- `results/tables/final/abstention_metrics.csv`: prompt-only and frozen-gate outcomes.
- `results/tables/final/risk_coverage.csv`, `answerability_precision_recall.csv`, `gate_only_sweep.csv`, `logit_discrimination.csv`: selective prediction diagnostics.
- `results/tables/final/paired_statistics.csv`: paired bootstrap intervals and exact McNemar tests.
- `results/tables/final/region_evaluation.csv`, `error_counts.csv`: grounding and error taxonomy.
- `results/plots/final/`: five analysis plots and, when the original PNGs are present, five side-by-side evidence overlays.
- `data/benchmark/answer_review.csv`: transparent answer-review judgments; one AI-assisted reference reviewer, not an independently validated human annotation.
- `docs/RESEARCH_REPORT.md`: results and research limitations.

The report and bundled plots were generated from the provided experiment outputs. The original image files were not uploaded with the evaluation inputs, so the evidence-overlay drawing code is provided for local execution and has not been visually verified against your actual image files here.

Do not change the eval questions, gold answers, or model settings to improve reported test results. If any review judgment is independently corrected, rerun the evaluator and update the report. Keep original model predictions unchanged. For public GitHub, do not redistribute model weights, raw PDFs or images unless licensed; preserve source manifests and reproducibility code.

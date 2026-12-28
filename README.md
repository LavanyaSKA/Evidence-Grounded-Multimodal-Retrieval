# Evidence-Grounded Multimodal Retrieval & Selective Abstention

An empirical study of multimodal retrieval, evidence-grounded question answering, and selective abstention on technical datasheets.

## Overview

- 10 technical documents covering 239 pages.
- 84 benchmark questions across three experimental splits.
- Dense, sparse, hybrid, cross-encoder and visual retrieval.
- Oracle experiments and automatic region selection.
- Statistical validation and systematic failure analysis.

## Fresh Challenge Results

| Metric | Original | Extended |
|---|---:|---:|
| Recall@3 | 75.00% | 91.67% |
| Answer accuracy | 50.00% | 50.00% |
| Unanswerable rejection | 25.00% | 87.50% |
| Citation accuracy | 29.17% | 41.67% |
| Overall task accuracy | 43.75% | 59.38% |

## Technology Stack

Python, PyMuPDF, FAISS, BM25, MiniLM, ColSmol, Qwen2.5-VL, scikit-learn and Matplotlib.

## Research Findings

Improved evidence retrieval does not necessarily improve answer correctness. Component-aware retrieval substantially reduces unsupported responses, while technical visual reasoning remains challenging.

## Documentation

- [Research report](docs/RESEARCH_REPORT.md)
- [Evaluation instructions](docs/RUN_EVALUATION.md)
- Experimental outputs: `results/`
- Implementation: `src/` and `scripts/`

## Limitations

Small single-manufacturer corpus, AI-assisted annotations, limited statistical power and weak fine-grained visual grounding. Reported improvements are descriptive rather than statistically significant.

## Reproducibility

Source PDFs, generated page images, model caches and virtual environments are excluded from version control. The preprocessing scripts regenerate the necessary corpus artifacts.

## Extended Research Study

- [Research extension and fresh challenge results](docs/RESEARCH_EXTENSION.md)

"""Compare dense, BM25-only and hybrid retrieval on development queries."""

import json
import sys

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))

from src.dense_retrieval import (
    build_or_load_dense_index,
)

from src.hybrid_retrieval import (
    SparseRetriever,
    HybridRetriever,
    RRF_K,
    BM25_K1,
    BM25_B,
)

from src.retrieval_evaluation import (
    load_benchmark,
    evaluate_retriever,
    save_table,
)


def main():

    questions = load_benchmark("dev")

    dense, manifest = (
        build_or_load_dense_index()
    )

    sparse = SparseRetriever(
        dense.chunks
    )

    hybrid = HybridRetriever(
        dense,
        sparse,
    )

    experiments = [
        ("A_dense", dense),
        ("BM25_only", sparse),
        ("B_hybrid", hybrid),
    ]

    comparison = []

    for config, retriever in experiments:

        summaries = evaluate_retriever(
            retriever,
            questions,
            config,
            split="dev",
        )

        comparison.extend(summaries)

    save_table(
        comparison,
        ROOT / "results" / "tables" /
        "retrieval_comparison_dev.csv",
    )

    config = {
        "benchmark_version": 2,
        "model_id": manifest["model_id"],
        "model_revision": manifest["model_revision"],
        "dense_index_hash": manifest["index_sha256"],
        "bm25_k1": BM25_K1,
        "bm25_b": BM25_B,
        "rrf_k": RRF_K,
        "page_aggregation": "maximum_chunk_score",
        "reranker_candidate_depth": 20,
        "final_retrieval_depth": 3,
    }

    config_path = (
        ROOT / "configs" /
        "retrieval_config.json"
    )

    config_path.write_text(
        json.dumps(config, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("DEVELOPMENT RETRIEVAL COMPARISON")
    print("=" * 70)

    print(
        f"{'Configuration':<18}"
        f"{'R@1':>9}"
        f"{'R@3':>9}"
        f"{'R@20':>9}"
        f"{'MRR@10':>10}"
    )

    for row in comparison:

        if row["category"] != "overall":
            continue

        print(
            f"{row['config']:<18}"
            f"{row['recall_at_1']:>9.4f}"
            f"{row['recall_at_3']:>9.4f}"
            f"{row['recall_at_20']:>9.4f}"
            f"{row['mrr_at_10']:>10.4f}"
        )

    print("\nCONFIG B DEVELOPMENT RUN: COMPLETE")


if __name__ == "__main__":
    main()

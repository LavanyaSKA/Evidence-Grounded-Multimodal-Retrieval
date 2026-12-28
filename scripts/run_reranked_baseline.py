"""Run cross-encoder reranking on development queries."""

import csv
import json
import sys

from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))

from src.dense_retrieval import (
    build_or_load_dense_index,
)

from src.hybrid_retrieval import (
    SparseRetriever,
    HybridRetriever,
)

from src.reranker import (
    load_cross_encoder,
    CrossEncoderRetriever,
)

from src.retrieval_evaluation import (
    load_benchmark,
    evaluate_retriever,
    save_table,
)


def main():

    questions = load_benchmark("dev")

    dense, dense_manifest = (
        build_or_load_dense_index()
    )

    sparse = SparseRetriever(
        dense.chunks
    )

    hybrid = HybridRetriever(
        dense,
        sparse,
    )

    model, reranker_manifest = (
        load_cross_encoder()
    )

    reranker = CrossEncoderRetriever(
        hybrid,
        dense.chunks,
        model,
    )

    summaries = evaluate_retriever(
        reranker,
        questions,
        "C_reranked",
        split="dev",
    )

    comparison_path = (
        ROOT / "results" / "tables" /
        "retrieval_comparison_dev.csv"
    )

    with comparison_path.open(
        encoding="utf-8"
    ) as source:

        previous = [
            row
            for row in csv.DictReader(source)
            if row["config"] != "C_reranked"
        ]

    comparison = previous + summaries

    save_table(
        comparison,
        comparison_path,
    )

    prediction_path = (
        ROOT / "results" / "predictions" /
        "retrieval_C_reranked_dev.json"
    )

    predictions = json.loads(
        prediction_path.read_text(
            encoding="utf-8"
        )
    )

    answerable_scores = [
        row["top_score"]
        for row in predictions
        if row["answerable"]
    ]

    unanswerable_scores = [
        row["top_score"]
        for row in predictions
        if not row["answerable"]
    ]

    print("\n" + "=" * 70)
    print("RAW RERANKER LOGIT ANALYSIS")
    print("=" * 70)

    for label, scores in [
        ("Answerable", answerable_scores),
        ("Unanswerable", unanswerable_scores),
    ]:

        print(
            f"{label:<15} "
            f"Mean: {mean(scores):.4f} "
            f"Min: {min(scores):.4f} "
            f"Max: {max(scores):.4f}"
        )

    config_path = (
        ROOT / "configs" /
        "reranker_config.json"
    )

    config_path.write_text(
        json.dumps(
            {
                **reranker_manifest,
                "dense_index_hash": (
                    dense_manifest["index_sha256"]
                ),
                "benchmark_version": 2,
            },
            indent=4,
        ),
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
            f"{float(row['recall_at_1']):>9.4f}"
            f"{float(row['recall_at_3']):>9.4f}"
            f"{float(row['recall_at_20']):>9.4f}"
            f"{float(row['mrr_at_10']):>10.4f}"
        )

    print("\nCONFIG C DEVELOPMENT RUN: COMPLETE")


if __name__ == "__main__":
    main()

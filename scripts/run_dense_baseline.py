"""Evaluate Config A using the development benchmark only."""

import csv
import json
import sys
import time

from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT))

from src.dense_retrieval import (
    build_or_load_dense_index,
    sha256_file,
)


BENCHMARK_DIR = ROOT / "data" / "benchmark"

DEV_PATH = BENCHMARK_DIR / "dev_set.json"

BENCHMARK_MANIFEST = (
    BENCHMARK_DIR / "benchmark_manifest.json"
)

PREDICTIONS_DIR = ROOT / "results" / "predictions"
TABLES_DIR = ROOT / "results" / "tables"


def load_development_set():

    manifest = json.loads(
        BENCHMARK_MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    if (
        sha256_file(DEV_PATH)
        != manifest["files"]["dev_set.json"]
    ):
        raise RuntimeError(
            "Development benchmark checksum mismatch"
        )

    records = json.loads(
        DEV_PATH.read_text(encoding="utf-8")
    )

    if len(records) != 12:
        raise ValueError(
            "Expected 12 development questions"
        )

    return records


def evaluate_query(retriever, item):

    start = time.perf_counter()

    ranked = retriever.rank_pages(
        item["query"],
        limit=20,
    )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    gold = set(item["gold_page_ids"])

    relevant_rank = next(
        (
            result["rank"]
            for result in ranked
            if result["page_id"] in gold
        ),
        None,
    )

    record = {
        "id": item["id"],
        "query": item["query"],
        "category": item["category"],
        "answerable": item["answerable"],
        "gold_page_ids": item["gold_page_ids"],
        "ranked_pages": ranked,
        "max_dense_score": ranked[0]["score"],
        "latency_ms": latency_ms,
        "first_relevant_rank": (
            relevant_rank
            if item["answerable"]
            else None
        ),
    }

    if item["answerable"]:

        for k in [1, 3, 5, 10]:

            record[f"hit_at_{k}"] = int(
                relevant_rank is not None
                and relevant_rank <= k
            )

        record["reciprocal_rank_at_10"] = (
            1.0 / relevant_rank
            if relevant_rank is not None
            and relevant_rank <= 10
            else 0.0
        )

    return record


def summarize(predictions):

    summaries = []

    for category in [
        "overall",
        "text",
        "table",
        "diagram",
    ]:

        subset = [
            record
            for record in predictions
            if record["answerable"]
            and (
                category == "overall"
                or record["category"] == category
            )
        ]

        if not subset:
            continue

        summaries.append({
            "config": "A_dense",
            "split": "dev",
            "category": category,
            "question_count": len(subset),
            "recall_at_1": mean(
                row["hit_at_1"]
                for row in subset
            ),
            "recall_at_3": mean(
                row["hit_at_3"]
                for row in subset
            ),
            "recall_at_5": mean(
                row["hit_at_5"]
                for row in subset
            ),
            "recall_at_10": mean(
                row["hit_at_10"]
                for row in subset
            ),
            "mrr_at_10": mean(
                row["reciprocal_rank_at_10"]
                for row in subset
            ),
            "mean_latency_ms": mean(
                row["latency_ms"]
                for row in subset
            ),
        })

    return summaries


def main():

    PREDICTIONS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    questions = load_development_set()

    print("=" * 70)
    print("CONFIG A - DENSE RETRIEVAL BASELINE")
    print("=" * 70)

    retriever, manifest = (
        build_or_load_dense_index()
    )

    predictions = []

    print("\nDEVELOPMENT SET RESULTS")

    for item in questions:

        record = evaluate_query(
            retriever,
            item,
        )

        predictions.append(record)

        rank = record["first_relevant_rank"]

        rank_label = (
            str(rank)
            if rank is not None
            else "N/A"
        )

        print(
            f"{item['id']:<8} "
            f"{item['category']:<15} "
            f"First gold rank: {rank_label:<4} "
            f"Score: "
            f"{record['max_dense_score']:.4f}"
        )

    summaries = summarize(predictions)

    predictions_path = (
        PREDICTIONS_DIR /
        "config_a_dev_retrieval.json"
    )

    predictions_path.write_text(
        json.dumps(
            predictions,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    metrics_path = (
        TABLES_DIR /
        "config_a_dev_metrics.csv"
    )

    with metrics_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as output:

        writer = csv.DictWriter(
            output,
            fieldnames=list(
                summaries[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(summaries)

    print("\n" + "=" * 70)
    print("RETRIEVAL METRICS - ANSWERABLE QUERIES")
    print("=" * 70)

    print(
        f"{'Category':<12}"
        f"{'N':>5}"
        f"{'R@1':>9}"
        f"{'R@3':>9}"
        f"{'R@5':>9}"
        f"{'MRR@10':>10}"
    )

    for row in summaries:

        print(
            f"{row['category']:<12}"
            f"{row['question_count']:>5}"
            f"{row['recall_at_1']:>9.4f}"
            f"{row['recall_at_3']:>9.4f}"
            f"{row['recall_at_5']:>9.4f}"
            f"{row['mrr_at_10']:>10.4f}"
        )

    print("\nINDEX SUMMARY")
    print(
        f"Pages indexed: "
        f"{manifest['page_count']}"
    )

    print(
        f"Chunks indexed: "
        f"{manifest['chunk_count']}"
    )

    print(
        f"Embedding dimension: "
        f"{manifest['embedding_dimension']}"
    )

    print("\nCONFIG A DEVELOPMENT RUN: COMPLETE")


if __name__ == "__main__":
    main()

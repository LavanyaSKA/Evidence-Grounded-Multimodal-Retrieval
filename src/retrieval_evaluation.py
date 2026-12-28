"""Shared retrieval evaluation for controlled ablation experiments."""

import csv
import hashlib
import json
import time

from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent.parent

BENCHMARK_DIR = ROOT / "data" / "benchmark"
PREDICTIONS_DIR = ROOT / "results" / "predictions"
TABLES_DIR = ROOT / "results" / "tables"

RETRIEVAL_DEPTH = 20


def load_benchmark(split="dev"):

    if split not in {"dev", "eval"}:
        raise ValueError("Invalid benchmark split")

    manifest = json.loads(
        (BENCHMARK_DIR / "benchmark_manifest.json")
        .read_text(encoding="utf-8")
    )

    if manifest.get("benchmark_version") != 2:
        raise RuntimeError(
            "Benchmark version 2 is required"
        )

    filename = f"{split}_set.json"
    path = BENCHMARK_DIR / filename

    checksum = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if checksum != manifest["files"][filename]:
        raise RuntimeError(
            "Benchmark checksum mismatch"
        )

    records = json.loads(
        path.read_text(encoding="utf-8")
    )

    expected_count = (
        12 if split == "dev" else 40
    )

    if len(records) != expected_count:
        raise RuntimeError(
            "Unexpected benchmark size"
        )

    return records


def evaluate_query(retriever, item):

    start = time.perf_counter()

    ranked = retriever.rank_pages(
        item["query"],
        limit=RETRIEVAL_DEPTH,
    )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    page_ids = [
        row["page_id"] for row in ranked
    ]

    if len(page_ids) != len(set(page_ids)):
        raise RuntimeError(
            "Duplicate pages in retrieval ranking"
        )

    gold = set(item["gold_page_ids"])

    first_rank = next(
        (
            row["rank"]
            for row in ranked
            if row["page_id"] in gold
        ),
        None,
    )

    result = {
        "id": item["id"],
        "query": item["query"],
        "category": item["category"],
        "answerable": item["answerable"],
        "gold_page_ids": item["gold_page_ids"],
        "ranked_pages": ranked,
        "top_score": (
            ranked[0]["score"]
            if ranked else None
        ),
        "first_relevant_rank": first_rank,
        "latency_ms": latency_ms,
    }

    if item["answerable"]:

        for k in [1, 3, 5, 10, 20]:

            result[f"hit_at_{k}"] = int(
                first_rank is not None
                and first_rank <= k
            )

        result["reciprocal_rank_at_10"] = (
            1.0 / first_rank
            if first_rank is not None
            and first_rank <= 10
            else 0.0
        )

    return result


def summarize(predictions, config, split):

    summaries = []

    for category in [
        "overall", "text", "table", "diagram"
    ]:

        subset = [
            row
            for row in predictions
            if row["answerable"]
            and (
                category == "overall"
                or row["category"] == category
            )
        ]

        if not subset:
            continue

        summary = {
            "config": config,
            "split": split,
            "category": category,
            "question_count": len(subset),
        }

        for k in [1, 3, 5, 10, 20]:

            summary[f"recall_at_{k}"] = mean(
                row[f"hit_at_{k}"]
                for row in subset
            )

        summary["mrr_at_10"] = mean(
            row["reciprocal_rank_at_10"]
            for row in subset
        )

        summary["mean_latency_ms"] = mean(
            row["latency_ms"]
            for row in subset
        )

        summaries.append(summary)

    return summaries


def save_table(records, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as output:

        writer = csv.DictWriter(
            output,
            fieldnames=list(records[0].keys()),
        )

        writer.writeheader()
        writer.writerows(records)


def evaluate_retriever(
    retriever,
    questions,
    config,
    split="dev",
):

    PREDICTIONS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "=" * 70)
    print(f"CONFIGURATION: {config}")
    print("=" * 70)

    predictions = []

    for item in questions:

        record = evaluate_query(
            retriever,
            item,
        )

        predictions.append(record)

        rank = record["first_relevant_rank"]

        print(
            f"{record['id']:<8} "
            f"{record['category']:<15} "
            f"Gold rank: "
            f"{str(rank):<5} "
            f"Score: {record['top_score']:.4f}"
        )

    summaries = summarize(
        predictions,
        config,
        split,
    )

    path = (
        PREDICTIONS_DIR /
        f"retrieval_{config}_{split}.json"
    )

    path.write_text(
        json.dumps(
            predictions,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    save_table(
        summaries,
        TABLES_DIR /
        f"retrieval_{config}_{split}.csv",
    )

    print("\nCATEGORY METRICS")

    for row in summaries:

        print(
            f"{row['category']:<12} "
            f"R@1: {row['recall_at_1']:.4f} "
            f"R@3: {row['recall_at_3']:.4f} "
            f"R@20: {row['recall_at_20']:.4f} "
            f"MRR@10: {row['mrr_at_10']:.4f}"
        )

    return summaries

"""Run Config D on a verified Colab bundle without consulting gold pages for ranking."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.retrieval_evaluation import load_benchmark, evaluate_retriever, save_table
from src.visual_retrieval import load_page_records, load_or_build_visual_index, VisualRetriever, RRF_K


def verify_bundle(split):
    manifest = json.loads((ROOT / "transfer_manifest.json").read_text(encoding="utf-8"))
    if manifest["split"] != split or manifest["benchmark_version"] != 2:
        raise RuntimeError("Incorrect exported benchmark split/version")
    for rel, expected in manifest["files"].items():
        path = ROOT / rel
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Bundle checksum mismatch: {rel}")
    print("[PASS] Transfer bundle checksums", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "eval"], default="dev")
    split = parser.parse_args().split
    bundle = verify_bundle(split)
    questions = load_benchmark(split)
    c = json.loads((ROOT / f"results/predictions/retrieval_C_reranked_{split}.json").read_text(encoding="utf-8"))
    if [(q["id"], q["query"]) for q in questions] != [(p["id"], p["query"]) for p in c]:
        raise RuntimeError("Config C predictions do not match the selected questions")
    pages = load_page_records()
    model, embeddings, manifest = load_or_build_visual_index(
        pages, bundle["files"]["data/processed/page_records.jsonl"],
    )
    visual = VisualRetriever(model, embeddings, c)
    summary = evaluate_retriever(visual, questions, "D_multimodal", split=split)
    comparison_path = ROOT / f"results/tables/retrieval_comparison_{split}.csv"
    with comparison_path.open(encoding="utf-8") as source:
        previous = [row for row in csv.DictReader(source) if row["config"] != "D_multimodal"]
    combined = previous + summary
    save_table(combined, ROOT / f"results/tables/retrieval_comparison_with_visual_{split}.csv")
    config = {
        **manifest, "rrf_k": RRF_K, "rerank_pool": "Config C top 20",
        "fusion": "equal_weight_rrf_cross_encoder_rank_and_visual_maxsim_rank",
        "benchmark_version": 2,
        "latency_scope": "visual reranking with cached Config C candidates, not end-to-end",
    }
    (ROOT / "configs/visual_retrieval_config.json").write_text(
        json.dumps(config, indent=4), encoding="utf-8"
    )
    print("\nDEVELOPMENT RETRIEVAL COMPARISON" if split == "dev" else "\nEVALUATION RETRIEVAL COMPARISON")
    for row in combined:
        if row["category"] == "overall":
            print(f"{row['config']:<18} R@3={float(row['recall_at_3']):.4f} "
                  f"R@20={float(row['recall_at_20']):.4f} MRR@10={float(row['mrr_at_10']):.4f}")
    print(f"CONFIG D {split.upper()} RETRIEVAL: COMPLETE", flush=True)


if __name__ == "__main__":
    main()

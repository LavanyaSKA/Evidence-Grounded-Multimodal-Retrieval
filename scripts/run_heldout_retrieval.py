"""Freeze the development protocol, then run held-out A/B/C retrieval."""
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dense_retrieval import build_or_load_dense_index
from src.hybrid_retrieval import SparseRetriever, HybridRetriever
from src.reranker import load_cross_encoder, CrossEncoderRetriever
from src.retrieval_evaluation import load_benchmark, evaluate_retriever, save_table

CONFIGS = ROOT / "configs"
PRED = ROOT / "results" / "predictions"
LOCK = CONFIGS / "heldout_protocol.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_threshold(scores, labels):
    """Select a raw-logit threshold on dev only by balanced accuracy."""
    if not scores or not all(math.isfinite(s) for s in scores):
        raise ValueError("Invalid development scores")
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if not n_pos or not n_neg:
        raise ValueError("Both classes are required")
    values = sorted(set(scores))
    thresholds = [values[0] - 1.0]
    thresholds += [(a + b) / 2.0 for a, b in zip(values, values[1:])]
    thresholds.append(values[-1] + 1.0)
    trials = []
    for tau in thresholds:
        tp = sum(s >= tau and y for s, y in zip(scores, labels))
        tn = sum(s < tau and not y for s, y in zip(scores, labels))
        trials.append({
            "threshold": tau,
            "balanced_accuracy": 0.5 * (tp / n_pos + tn / n_neg),
            "answerable_acceptance": tp / n_pos,
            "unanswerable_rejection": tn / n_neg,
            "coverage": sum(s >= tau for s in scores) / len(scores),
        })
    # In a tie, prefer greater coverage; then the smaller threshold.
    best = max(trials, key=lambda r: (
        r["balanced_accuracy"], r["coverage"], -r["threshold"]
    ))
    return best, trials


def freeze_protocol():
    dev = load_benchmark("dev")
    c_path = PRED / "retrieval_C_reranked_dev.json"
    d_path = PRED / "retrieval_D_multimodal_dev.json"
    c, d = read_json(c_path), read_json(d_path)
    keys = [(q["id"], q["query"]) for q in dev]
    for rows in (c, d):
        if [(q["id"], q["query"]) for q in rows] != keys:
            raise RuntimeError("Development prediction identity mismatch")
    scores = []
    labels = []
    for q, a, b in zip(dev, c, d):
        ac, bd = a["ranked_pages"], b["ranked_pages"]
        if len(ac) != 20 or len(bd) != 20:
            raise RuntimeError("Expected 20 candidates per query")
        if {p["page_id"] for p in ac} != {p["page_id"] for p in bd}:
            raise RuntimeError("C/D candidate pool mismatch")
        s = max(float(p["cross_encoder_logit"]) for p in ac)
        if not math.isclose(s, float(a["top_score"]), abs_tol=1e-6):
            raise RuntimeError("Config C top-score mismatch")
        scores.append(s)
        labels.append(bool(q["answerable"]))

    best, trials = fit_threshold(scores, labels)
    config_files = [
        CONFIGS / "retrieval_config.json",
        CONFIGS / "reranker_config.json",
        CONFIGS / "visual_retrieval_config.json",
    ]
    settings = {p.stem: read_json(p) for p in config_files}
    if any(v.get("benchmark_version") != 2 for v in settings.values()):
        raise RuntimeError("Expected benchmark version 2")
    protocol = {
        "benchmark_version": 2,
        "selection_split": "dev",
        "heldout_split": "eval",
        "retrieval_depth": 20,
        "answer_evidence_page_count": 3,
        "settings": settings,
        "input_sha256": {
            p.relative_to(ROOT).as_posix(): sha256(p)
            for p in config_files + [c_path, d_path,
                ROOT / "data/benchmark/benchmark_manifest.json"]
        },
        "abstention": {
            "score": "maximum raw Config C cross-encoder logit",
            "accept_rule": "score >= threshold",
            "selection_objective": "development balanced accuracy; ties favor coverage",
            "chosen": best,
            "development_sweep": trials,
            "note": "A threshold is not a calibrated probability; development n=12.",
        },
    }
    if LOCK.exists():
        if read_json(LOCK) != protocol:
            raise RuntimeError("Locked protocol differs; investigate rather than overwrite")
    else:
        LOCK.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("[PASS] Development protocol locked before held-out retrieval", flush=True)
    print(f"Abstention threshold: {best['threshold']:.6f}", flush=True)
    print(f"Dev balanced accuracy: {best['balanced_accuracy']:.4f}", flush=True)
    return protocol


def main():
    protocol = freeze_protocol()
    questions = load_benchmark("eval")
    dense, dense_manifest = build_or_load_dense_index()
    expected = protocol["settings"]["retrieval_config"]
    if dense_manifest["index_sha256"] != expected["dense_index_hash"]:
        raise RuntimeError("Dense index differs from development")
    if dense_manifest["model_revision"] != expected["model_revision"]:
        raise RuntimeError("Dense model revision differs from development")
    sparse = SparseRetriever(dense.chunks)
    hybrid = HybridRetriever(dense, sparse)
    model, reranker_manifest = load_cross_encoder()
    if reranker_manifest["model_revision"] != protocol["settings"]["reranker_config"]["model_revision"]:
        raise RuntimeError("Reranker revision differs from development")
    reranker = CrossEncoderRetriever(hybrid, dense.chunks, model)

    rows = []
    for config, retriever in [
        ("A_dense", dense),
        ("BM25_only", sparse),
        ("B_hybrid", hybrid),
        ("C_reranked", reranker),
    ]:
        rows.extend(evaluate_retriever(retriever, questions, config, split="eval"))
    save_table(rows, ROOT / "results/tables/retrieval_comparison_eval.csv")
    print("\nHELD-OUT RETRIEVAL COMPARISON (30 ANSWERABLE QUERIES)")
    for r in rows:
        if r["category"] == "overall":
            print(f"{r['config']:<16} R@1={r['recall_at_1']:.4f} "
                  f"R@3={r['recall_at_3']:.4f} R@20={r['recall_at_20']:.4f} "
                  f"MRR@10={r['mrr_at_10']:.4f}")
    print("HELD-OUT A/B/C RETRIEVAL: COMPLETE", flush=True)


if __name__ == "__main__":
    main()

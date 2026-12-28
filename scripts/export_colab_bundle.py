"""Export only the requested benchmark split, corpus images and retrieval artifacts."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "eval"], default="dev")
    args = parser.parse_args()
    split = args.split
    manifest_path = ROOT / "data/benchmark/benchmark_manifest.json"
    bm = json.loads(manifest_path.read_text(encoding="utf-8"))
    bench = ROOT / f"data/benchmark/{split}_set.json"
    if bm.get("benchmark_version", bm.get("version")) not in (2, "2") or digest(bench) != bm["files"][bench.name]:
        raise RuntimeError("Benchmark version or hash mismatch")
    questions = json.loads(bench.read_text(encoding="utf-8"))
    pred = ROOT / f"results/predictions/retrieval_C_reranked_{split}.json"
    c = json.loads(pred.read_text(encoding="utf-8"))
    if [(q["id"], q["query"]) for q in questions] != [(p["id"], p["query"]) for p in c]:
        raise RuntimeError("Config C predictions do not match benchmark")
    page_path = ROOT / "data/processed/page_records.jsonl"
    with page_path.open(encoding="utf-8") as source:
        pages = [json.loads(line) for line in source if line.strip()]
    if len(pages) != 239 or len({p["page_id"] for p in pages}) != 239:
        raise RuntimeError("Unexpected page count")
    paths = [
        f"data/benchmark/{split}_set.json", "data/benchmark/benchmark_manifest.json",
        "data/processed/page_records.jsonl", "data/corpus_manifest.json",
        "configs/retrieval_config.json", "configs/reranker_config.json",
        "src/retrieval_evaluation.py", "src/visual_retrieval.py",
        "scripts/run_visual_retrieval.py",
        f"results/predictions/retrieval_A_dense_{split}.json",
        f"results/predictions/retrieval_B_hybrid_{split}.json",
        f"results/predictions/retrieval_C_reranked_{split}.json",
        f"results/tables/retrieval_comparison_{split}.csv",
    ]
    paths.extend(Path(page["image_path"]).as_posix() for page in pages)
    output = ROOT / f"artifacts/colab_{split}_bundle.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for rel in paths:
            path = ROOT / rel
            if not path.is_file() or not path.resolve().is_relative_to(ROOT.resolve()):
                raise RuntimeError(f"Missing or invalid bundle file: {rel}")
            hashes[rel] = digest(path)
            z.write(path, rel)
        z.writestr("transfer_manifest.json", json.dumps({
            "split": split, "benchmark_version": 2, "files": hashes,
        }, indent=4))
    with zipfile.ZipFile(output) as z:
        if z.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")
    print(f"[PASS] Exported {len(paths)} files")
    print(f"[PASS] {split} benchmark only; {len(pages)} image pages")
    print(f"Upload this file to Colab: {output}")
    print(f"ZIP size: {output.stat().st_size / 1024**2:.1f} MiB")


if __name__ == "__main__":
    main()

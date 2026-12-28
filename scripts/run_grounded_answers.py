"""Controlled answer-generation ablation; no gold answers are passed to the model."""
import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
TOP_K = 3
MAX_PAGE_CHARS = 12000
MAX_NEW_TOKENS = 256
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1024 * 28 * 28

EXPERIMENTS = (
    ("A_dense", "A_dense", False),
    ("B_hybrid", "B_hybrid", False),
    ("C_reranked", "C_reranked", False),
    ("D_text_diagnostic", "D_multimodal", False),
    ("D_multimodal", "D_multimodal", True),
)
PROMPT = """You answer technical questions using ONLY the supplied evidence pages.
Use the exact component named in the question; never substitute similar components.
Do not use prior knowledge, guesses, or values from unsupported operating conditions.
If the evidence is insufficient, return NOT_FOUND exactly.
For an answer, cite one supplied page_id that directly supports it.
Return ONLY a JSON object with these keys:
{"answer":"concise answer or NOT_FOUND","page_id":"supplied page ID or null",
"evidence_quote":"verbatim supporting text or null",
"evidence_region":"specific visual location/figure or null",
"bbox_norm":[0.0,0.0,1.0,1.0]}
For bbox_norm provide [left,top,right,bottom] in normalized 0 to 1 page coordinates
only when visual evidence supports the answer, otherwise null.
For NOT_FOUND, all evidence and citation fields must be null.
Preserve units, signs, and conditions. For charts a reasonable approximate value is allowed.
"""


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def parse_response(raw, page_ids, image_mode):
    """Validate structure, preserve malformed outputs as failures, never infer a citation."""
    s = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, flags=re.S | re.I)
    if fence:
        s = fence.group(1)
    try:
        obj = json.loads(s)
        answer = obj["answer"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("empty or non-string answer")
        answer = answer.strip()
    except (ValueError, TypeError, KeyError):
        return {
            "answer": None, "page_id": None, "evidence_quote": None,
            "evidence_region": None, "bbox_norm": None,
            "parse_status": "INVALID_JSON", "citation_in_retrieved_pages": False,
        }
    page_id = obj.get("page_id")
    if not isinstance(page_id, str):
        page_id = None
    quote = obj.get("evidence_quote")
    region = obj.get("evidence_region")
    box = obj.get("bbox_norm")
    box_valid = False
    if image_mode and isinstance(box, list) and len(box) == 4:
        if all(isinstance(v, (int, float)) and not isinstance(v, bool)
               and math.isfinite(v) and 0 <= v <= 1 for v in box):
            box_valid = box[0] < box[2] and box[1] < box[3]
    if not box_valid:
        box = None
    return {
        "answer": answer,
        "page_id": page_id,
        "evidence_quote": quote if isinstance(quote, str) else None,
        "evidence_region": region if isinstance(region, str) else None,
        "bbox_norm": box,
        "parse_status": "OK",
        "citation_in_retrieved_pages": page_id in page_ids,
    }


def load_inputs(split, pages):
    """Extract only query text and retrieved IDs; labels are not used by inference."""
    benchmark = ROOT / f"data/benchmark/{split}_set.json"
    manifest = read_json(ROOT / "data/benchmark/benchmark_manifest.json")
    if manifest.get("benchmark_version") != 2 or sha256(benchmark) != manifest["files"][benchmark.name]:
        raise RuntimeError("Benchmark identity mismatch")
    bench = read_json(benchmark)
    expected = [(x["id"], x["query"]) for x in bench]
    if len(expected) != (12 if split == "dev" else 40):
        raise RuntimeError("Wrong split size")
    tasks = []
    for config, source, image_mode in EXPERIMENTS:
        path = ROOT / f"results/predictions/retrieval_{source}_{split}.json"
        predictions = read_json(path)
        if [(x["id"], x["query"]) for x in predictions] != expected:
            raise RuntimeError(f"Prediction/benchmark mismatch: {source}")
        for row in predictions:
            ids = [p["page_id"] for p in row["ranked_pages"][:TOP_K]]
            if len(ids) != TOP_K or len(set(ids)) != TOP_K or not all(i in pages for i in ids):
                raise RuntimeError(f"Invalid evidence: {row['id']}")
            tasks.append({
                "config": config, "split": split, "id": row["id"],
                "query": row["query"], "page_ids": ids, "image_mode": image_mode,
            })
    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "eval", "both"], default="dev")
    args = parser.parse_args()

    import torch
    import transformers
    from huggingface_hub import HfApi
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime.")
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    page_file = ROOT / "data/processed/page_records.jsonl"
    with page_file.open(encoding="utf-8-sig") as stream:
        pages = {p["page_id"]: p for line in stream if line.strip() for p in [json.loads(line)]}
    if len(pages) != 239:
        raise RuntimeError("Expected 239 unique page records")
    for page in pages.values():
        if not isinstance(page.get("text"), str):
            raise RuntimeError("Missing page text")

    out_dir = ROOT / "results/answers"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "configs/answer_generation_config.json"
    fixed = {
        "model_id": MODEL_ID, "top_k": TOP_K, "max_page_chars": MAX_PAGE_CHARS,
        "max_new_tokens": MAX_NEW_TOKENS, "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS,
        "seed": 42, "dtype": "float16", "decoding": "greedy",
        "prompt": PROMPT, "script_sha256": sha256(Path(__file__)),
        "page_records_sha256": sha256(page_file),
        "transformers_version": transformers.__version__,
        "torch_version": str(torch.__version__),
        "experiments": [list(x) for x in EXPERIMENTS],
    }
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if any(manifest.get(k) != v for k, v in fixed.items()):
            raise RuntimeError("Answering protocol changed; do not overwrite the locked run.")
        revision = manifest["model_revision"]
    else:
        revision = HfApi().model_info(MODEL_ID).sha
        if not revision:
            raise RuntimeError("Unresolved model revision")
        manifest = {**fixed, "model_revision": revision}
        write_json(manifest_path, manifest)

    print(f"Loading {MODEL_ID} @ {revision}; {torch.cuda.get_device_name(0)}", flush=True)
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, revision=revision, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=revision, torch_dtype=torch.float16,
        device_map={"": 0}, attn_implementation="sdpa",
    ).eval()

    def generate(task):
        content = [{"type": "text", "text": PROMPT + "\nQuestion: " + task["query"]}]
        images = []
        truncated = []
        for page_id in task["page_ids"]:
            page = pages[page_id]
            raw = page["text"]
            if len(raw) > MAX_PAGE_CHARS:
                truncated.append(page_id)
            content.append({
                "type": "text",
                "text": f"\n--- EVIDENCE PAGE {page_id} ---\n{raw[:MAX_PAGE_CHARS]}",
            })
            if task["image_mode"]:
                with Image.open(ROOT / page["image_path"]) as im:
                    images.append(im.convert("RGB"))
                content.append({"type": "image"})
        messages = [{"role": "user", "content": content}]
        chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        kwargs = {"text": [chat], "padding": True, "return_tensors": "pt"}
        if images:
            kwargs["images"] = images
        inputs = processor(**kwargs).to(device)
        start = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                num_beams=1,
            )
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        raw = processor.batch_decode(
            generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        parsed = parse_response(raw, task["page_ids"], task["image_mode"])
        return {
            **parsed, "raw_output": raw, "generation_latency_ms": elapsed,
            "truncated_page_ids": truncated,
            "input_tokens": int(inputs.input_ids.shape[1]),
        }

    splits = ["dev", "eval"] if args.split == "both" else [args.split]
    protocol_hash = sha256(manifest_path)
    for split in splits:
        if split == "eval" and not all(
            (out_dir / f"answers_{c}_dev.json").is_file() for c, _, _ in EXPERIMENTS
        ):
            raise RuntimeError("Complete all dev answer generations before eval.")
        tasks = load_inputs(split, pages)
        checkpoint = out_dir / f"generation_cache_{split}.jsonl"
        cache = {}
        if checkpoint.exists():
            with checkpoint.open(encoding="utf-8") as stream:
                for line in stream:
                    entry = json.loads(line)
                    if entry["protocol_hash"] != protocol_hash:
                        raise RuntimeError("Checkpoint protocol mismatch")
                    cache[entry["key"]] = entry["result"]
        by_config = {c: [] for c, _, _ in EXPERIMENTS}
        for i, task in enumerate(tasks, 1):
            # Cache only identical ordered evidence, query, and modality.
            key = hashlib.sha256(json.dumps([
                task["query"], task["page_ids"], task["image_mode"]
            ], ensure_ascii=False).encode()).hexdigest()
            reused = key in cache
            if not reused:
                result = generate(task)
                entry = {"key": key, "protocol_hash": protocol_hash, "result": result}
                with checkpoint.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                cache[key] = result
            result = cache[key]
            cited = pages.get(result["page_id"]) if result["citation_in_retrieved_pages"] else None
            record = {
                **task, **result, "cache_reused": reused,
                "doc_name": cited["doc_name"] if cited else None,
                "page_num": cited["page_num"] if cited else None,
            }
            by_config[task["config"]].append(record)
            print(f"[{split} {i}/{len(tasks)}] {task['config']} {task['id']} "
                  f"{result['parse_status']} | {str(result['answer'])[:110]}"
                  f"{' [cache]' if reused else ''}", flush=True)
        for config, rows in by_config.items():
            write_json(out_dir / f"answers_{config}_{split}.json", rows)
        print(f"ANSWER GENERATION {split.upper()}: COMPLETE", flush=True)


if __name__ == "__main__":
    main()

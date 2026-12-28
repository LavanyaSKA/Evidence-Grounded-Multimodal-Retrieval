"""Post-hoc oracle study: isolate limitations of evidence selection and visual reasoning.

This uses annotated gold pages/regions on the existing benchmark, which has
already been inspected. It is NOT held-out retrieval or deployable inference.
Original predictions and frozen configuration files are never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

from run_grounded_answers import (
    PROMPT, read_json, write_json, sha256, parse_response,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "extensions" / "oracle"
CROP_MARGIN = 0.02


def crop_bounds(box, width, height):
    """Expand approximate reference box slightly to preserve plot/figure labels."""
    if not isinstance(box, list) or len(box) != 4 or not all(
        isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1
        for v in box
    ):
        raise ValueError(f"Invalid gold region: {box}")
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Degenerate reference region")
    return (
        max(0, math.floor((x0-CROP_MARGIN)*width)),
        max(0, math.floor((y0-CROP_MARGIN)*height)),
        min(width, math.ceil((x1+CROP_MARGIN)*width)),
        min(height, math.ceil((y1+CROP_MARGIN)*height)),
    )


def load_tasks(splits, pages):
    bm = read_json(ROOT / "data/benchmark/benchmark_manifest.json")
    tasks = []
    for split in splits:
        path = ROOT / f"data/benchmark/{split}_set.json"
        if bm["benchmark_version"] != 2 or sha256(path) != bm["files"][path.name]:
            raise RuntimeError("Benchmark checksum mismatch")
        for q in read_json(path):
            if not q["answerable"] or q["category"] not in {"table","diagram"}:
                continue
            pid = f"{q['target_doc_id']}__p{q['page_num']:04d}"
            if pid not in q["gold_page_ids"] or pid not in pages:
                raise RuntimeError(f"Canonical gold page missing: {q['id']}")
            variants = ["oracle_text", "oracle_full_page"]
            if q["category"] == "diagram":
                if q["gold_region_norm"] is None:
                    raise RuntimeError(f"No gold region for {q['id']}")
                variants.append("oracle_region")
            for variant in variants:
                tasks.append({
                    "split": split, "id": q["id"], "query": q["query"],
                    "category": q["category"], "variant": variant,
                    "page_id_supplied": pid,
                    "crop_box": q["gold_region_norm"] if variant == "oracle_region" else None,
                })
    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev","eval","both"], default="both")
    args = parser.parse_args()
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("Select the existing T4 GPU runtime")
    cfg_path = ROOT / "configs/answer_generation_config.json"
    cfg = read_json(cfg_path)
    if cfg["script_sha256"] != sha256(ROOT/"scripts/run_grounded_answers.py"):
        raise RuntimeError("Original answer-generation script differs from locked version")
    if cfg["prompt"] != PROMPT:
        raise RuntimeError("Original prompt differs")
    if cfg["transformers_version"] != transformers.__version__ or cfg["torch_version"] != str(torch.__version__):
        raise RuntimeError("Environment differs from the original generation run; use the same runtime")
    page_path = ROOT / "data/processed/page_records.jsonl"
    if sha256(page_path) != cfg["page_records_sha256"]:
        raise RuntimeError("Page checksum mismatch")
    pages = {}
    with page_path.open(encoding="utf-8-sig") as file:
        for line in file:
            p = json.loads(line)
            pages[p["page_id"]] = p
    if len(pages) != 239:
        raise RuntimeError("Corpus page count mismatch")

    splits = ["dev","eval"] if args.split=="both" else [args.split]
    tasks = load_tasks(splits, pages)
    for task in tasks:
        if task["variant"] != "oracle_text":
            path = ROOT / pages[task["page_id_supplied"]]["image_path"]
            if not path.is_file():
                raise FileNotFoundError(path)

    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "phase": "post_hoc_oracle_diagnostic",
        "not_deployable": True,
        "original_generation_config_sha256": sha256(cfg_path),
        "script_sha256": sha256(Path(__file__)),
        "crop_margin_normalized_page": CROP_MARGIN,
        "text_condition": "same canonical gold page text in every arm",
        "visual_condition": "original locked visual token cap for full page and crop",
        "gold_page_source": "benchmark canonical page_num, target_doc_id",
        "gold_region_source": "benchmark approximate figure boxes; oracle only",
        "scope": "table and diagram questions; crop only for diagrams",
        "model_revision": cfg["model_revision"],
        "note": "Existing benchmark has been evaluated before. No new held-out claims.",
    }
    config_path = OUT/"oracle_protocol.json"
    if config_path.exists() and read_json(config_path) != protocol:
        raise RuntimeError("Oracle protocol changed; preserve previous outputs")
    write_json(config_path, protocol)
    cache_path = OUT/"oracle_checkpoint.jsonl"
    cache = {}
    protocol_hash = sha256(config_path)
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as f:
            for line in f:
                r=json.loads(line)
                if r["protocol_hash"] != protocol_hash:
                    raise RuntimeError("Checkpoint protocol mismatch")
                cache[(r["split"],r["id"],r["variant"])]=r
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    device=torch.device("cuda:0")
    print(f"Loading locked Qwen revision {cfg['model_revision']}; {len(tasks)} diagnostic tasks",flush=True)
    processor=AutoProcessor.from_pretrained(
        cfg["model_id"],revision=cfg["model_revision"],
        min_pixels=cfg["min_pixels"],max_pixels=cfg["max_pixels"],
    )
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg["model_id"],revision=cfg["model_revision"],torch_dtype=torch.float16,
        device_map={"":0},attn_implementation="sdpa",
    ).eval()

    results=[]
    for i,task in enumerate(tasks,1):
        key=(task["split"],task["id"],task["variant"])
        if key in cache:
            results.append(cache[key])
            print(f"[{i}/{len(tasks)}] {' '.join(key)} [cache]",flush=True)
            continue
        pid=task["page_id_supplied"]
        page=pages[pid]
        text=page["text"]
        content=[
            {"type":"text","text":PROMPT+"\nQuestion: "+task["query"]},
            {"type":"text","text":f"\n--- EVIDENCE PAGE {pid} ---\n"+text[:cfg["max_page_chars"]]},
        ]
        images=[]
        image_size=None
        crop_px=None
        if task["variant"]!="oracle_text":
            with Image.open(ROOT/page["image_path"]) as im:
                im=im.convert("RGB")
                if task["variant"]=="oracle_region":
                    crop_px=crop_bounds(task["crop_box"],*im.size)
                    im=im.crop(crop_px)
                images.append(im)
                image_size=list(im.size)
            content.append({"type":"image"})
        chat=processor.apply_chat_template([{"role":"user","content":content}],
            tokenize=False,add_generation_prompt=True)
        kwargs={"text":[chat],"padding":True,"return_tensors":"pt"}
        if images: kwargs["images"]=images
        inputs=processor(**kwargs).to(device)
        start=time.perf_counter()
        with torch.inference_mode():
            generated=model.generate(**inputs,max_new_tokens=cfg["max_new_tokens"],
                do_sample=False,num_beams=1)
        torch.cuda.synchronize()
        raw=processor.batch_decode(generated[:,inputs.input_ids.shape[1]:],
            skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        parsed=parse_response(raw,[pid],bool(images))
        record={**task,**parsed,"raw_output":raw,"protocol_hash":protocol_hash,
            "latency_ms":(time.perf_counter()-start)*1000,
            "text_truncated":len(text)>cfg["max_page_chars"],
            "image_size_before_processor":image_size,"crop_px":crop_px,
            "bbox_coordinate_frame":"ambiguous_for_oracle_crop_not_scored" if crop_px else "page",
            "input_tokens":int(inputs.input_ids.shape[1])}
        with cache_path.open("a",encoding="utf-8") as file:
            file.write(json.dumps(record,ensure_ascii=False)+"\n")
            file.flush()
            os.fsync(file.fileno())
        results.append(record)
        print(f"[{i}/{len(tasks)}] {' '.join(key)} {parsed['parse_status']} | {str(parsed['answer'])[:120]}",flush=True)
    write_json(OUT/f"oracle_predictions_{args.split}.json",results)
    print(f"ORACLE DIAGNOSTICS COMPLETE: {len(results)} predictions",flush=True)


if __name__=="__main__":
    main()

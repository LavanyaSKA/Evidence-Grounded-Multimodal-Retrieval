"""Visual late-interaction reranking of the fixed Config C candidate pool."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from huggingface_hub import HfApi
from sentence_transformers import MultiVectorEncoder

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "vidore/colSmol-256M"
RRF_K = 60
CANDIDATE_DEPTH = 20
IMAGE_BATCH = 2
CACHE_DIR = ROOT / "artifacts" / "visual_index"


def load_page_records():
    with (ROOT / "data/processed/page_records.jsonl").open(encoding="utf-8") as src:
        return [json.loads(line) for line in src if line.strip()]


def load_or_build_visual_index(pages, corpus_hash):
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab before running visual indexing.")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "page_embeddings.pt"
    manifest_path = CACHE_DIR / "visual_manifest.json"
    settings = {
        "model_id": MODEL_ID, "page_records_sha256": corpus_hash,
        "page_count": len(pages), "dtype": "float16",
        "image_batch_size": IMAGE_BATCH,
        "device": torch.cuda.get_device_name(0),
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("model_id", "page_records_sha256", "page_count", "dtype"):
            if manifest[key] != settings[key]:
                raise RuntimeError(f"Visual cache mismatch: {key}")
        revision = manifest["model_revision"]
    else:
        revision = HfApi().model_info(MODEL_ID).sha
        if not revision:
            raise RuntimeError("Could not resolve visual model revision.")
        manifest = {**settings, "model_revision": revision}
    print(f"Loading {MODEL_ID} @ {revision}", flush=True)
    model = MultiVectorEncoder(
        MODEL_ID, revision=revision, device="cuda",
        model_kwargs={"torch_dtype": torch.float16},
        trust_remote_code=False,
    )
    model.eval()
    if cache_path.exists() and manifest_path.exists():
        embeddings = torch.load(cache_path, map_location="cpu", weights_only=True)
        if set(embeddings) != {page["page_id"] for page in pages}:
            raise RuntimeError("Visual cache page IDs differ from corpus.")
        print(f"[CACHE] {len(embeddings)} visual page embeddings", flush=True)
        return model, embeddings, manifest

    embeddings = {}
    for start in range(0, len(pages), IMAGE_BATCH):
        batch = pages[start:start + IMAGE_BATCH]
        images = []
        for page in batch:
            with Image.open(ROOT / page["image_path"]) as image:
                images.append(image.convert("RGB"))
        with torch.inference_mode():
            vectors = model.encode_document(
                images, batch_size=IMAGE_BATCH, show_progress_bar=False,
                convert_to_numpy=False,
            )
        if len(vectors) != len(batch):
            raise RuntimeError("Visual embedding count mismatch")
        for page, vector in zip(batch, vectors):
            vector = torch.as_tensor(vector).detach().cpu().to(torch.float16)
            if vector.ndim != 2 or not torch.isfinite(vector).all():
                raise RuntimeError(f"Invalid visual embedding: {page['page_id']}")
            embeddings[page["page_id"]] = vector
        if (start // IMAGE_BATCH) % 10 == 0 or start + IMAGE_BATCH >= len(pages):
            print(f"[INDEX] {len(embeddings)}/{len(pages)} pages", flush=True)
    temp_path = cache_path.with_suffix(".pt.tmp")
    torch.save(embeddings, temp_path)
    temp_path.replace(cache_path)
    manifest_path.write_text(json.dumps(manifest, indent=4), encoding="utf-8")
    return model, embeddings, manifest


class VisualRetriever:
    """Fuse image MaxSim rank with Config C rank using equal-weight RRF."""
    def __init__(self, model, embeddings, cross_predictions):
        self.model = model
        self.embeddings = embeddings
        # Only queries and model-produced candidate pages are used for ranking.
        self.rankings = {
            row["query"]: row["ranked_pages"][:CANDIDATE_DEPTH]
            for row in cross_predictions
        }

    def rank_pages(self, query, limit=None):
        candidates = self.rankings[query]
        if not candidates:
            raise RuntimeError("Empty Config C candidate pool")
        with torch.inference_mode():
            q = self.model.encode_query(
                [query], show_progress_bar=False, convert_to_numpy=False
            )[0]
            q = torch.as_tensor(q).detach().cpu().float()
            docs = [self.embeddings[page["page_id"]].float() for page in candidates]
            # The model's documented MaxSim similarity implementation.
            scores = self.model.similarity([q], docs)
        scores = np.asarray(scores.detach().cpu(), dtype=np.float32).reshape(-1)
        if len(scores) != len(candidates) or not np.isfinite(scores).all():
            raise RuntimeError("Invalid visual retrieval scores")
        visual_order = sorted(
            range(len(candidates)),
            key=lambda i: (-float(scores[i]), candidates[i]["page_id"]),
        )
        visual_ranks = {index: rank for rank, index in enumerate(visual_order, 1)}
        result = []
        for i, page in enumerate(candidates):
            cross_rank = int(page["rank"])
            visual_rank = visual_ranks[i]
            result.append({
                **page,
                "cross_encoder_rank": cross_rank,
                "cross_encoder_logit": float(page["cross_encoder_logit"]),
                "visual_maxsim": float(scores[i]),
                "visual_rank": visual_rank,
                "score": 1.0 / (RRF_K + cross_rank) + 1.0 / (RRF_K + visual_rank),
            })
        result.sort(key=lambda row: (-row["score"], row["cross_encoder_rank"], row["page_id"]))
        for rank, page in enumerate(result, 1):
            page["rank"] = rank
        return result if limit is None else result[:limit]

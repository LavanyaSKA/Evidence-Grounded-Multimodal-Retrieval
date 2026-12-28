"""Page-aware dense retrieval using MiniLM and FAISS."""

import hashlib
import json
from pathlib import Path

import faiss
import numpy as np
import torch

from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parent.parent

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 192
CHUNK_OVERLAP = 48
BATCH_SIZE = 32

PAGES_PATH = ROOT / "data" / "processed" / "page_records.jsonl"

INDEX_DIR = ROOT / "artifacts" / "indices"
INDEX_PATH = INDEX_DIR / "dense.index"
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
MANIFEST_PATH = INDEX_DIR / "dense_manifest.json"


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path):

    with path.open(encoding="utf-8") as source:
        return [
            json.loads(line)
            for line in source
            if line.strip()
        ]


def load_model(revision):

    print(f"Loading embedding model: {MODEL_ID}")
    print(f"Model revision: {revision}")

    model = SentenceTransformer(
        MODEL_ID,
        revision=revision,
        device="cpu",
        trust_remote_code=False,
    )

    model.eval()

    return model


def chunk_pages(pages, model):
    """Create overlapping token chunks without crossing page boundaries."""

    tokenizer = model.tokenizer

    if not tokenizer.is_fast:
        raise RuntimeError(
            "A fast tokenizer is required for character offsets."
        )

    chunks = []
    stride = CHUNK_SIZE - CHUNK_OVERLAP

    for page in pages:

        text = page["text"]

        if not text.strip():
            continue

        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False,
        )

        offsets = encoded["offset_mapping"]

        if not offsets:
            continue

        chunk_number = 0

        for start in range(0, len(offsets), stride):

            end = min(
                start + CHUNK_SIZE,
                len(offsets),
            )

            char_start = offsets[start][0]
            char_end = offsets[end - 1][1]

            body = text[char_start:char_end]

            if not body.strip():
                continue

            indexed_text = (
                f"{page['doc_id']}\n{body}"
            )

            token_count = len(
                tokenizer(
                    indexed_text,
                    add_special_tokens=True,
                    truncation=False,
                    verbose=False,
                )["input_ids"]
            )

            if token_count > model.max_seq_length:
                raise ValueError(
                    f"Chunk exceeds model limit: "
                    f"{page['page_id']}"
                )

            chunk_number += 1

            chunks.append({
                "chunk_id": (
                    f"{page['page_id']}__"
                    f"c{chunk_number:03d}"
                ),
                "page_id": page["page_id"],
                "doc_id": page["doc_id"],
                "doc_name": page["doc_name"],
                "page_num": page["page_num"],
                "text": body,
                "indexed_text": indexed_text,
                "char_start": char_start,
                "char_end": char_end,
                "token_count": token_count,
            })

            if end == len(offsets):
                break

    if not chunks:
        raise RuntimeError("No retrieval chunks were created")

    return chunks


class DenseRetriever:
    """Exact dense retrieval with page-level score aggregation."""

    def __init__(self, model, index, chunks):

        self.model = model
        self.index = index
        self.chunks = chunks

        if index.ntotal != len(chunks):
            raise RuntimeError(
                "Index and chunk metadata count mismatch"
            )

    def rank_pages(self, query, limit=None):

        query_vector = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        query_vector = np.ascontiguousarray(
            query_vector,
            dtype=np.float32,
        )

        scores, indices = self.index.search(
            query_vector,
            self.index.ntotal,
        )

        candidates = []

        for score, index_id in zip(
            scores[0],
            indices[0],
        ):

            if index_id < 0:
                continue

            chunk = self.chunks[int(index_id)]

            candidates.append((
                float(score),
                chunk,
            ))

        candidates.sort(
            key=lambda item: (
                -item[0],
                item[1]["chunk_id"],
            )
        )

        best_per_page = {}

        for score, chunk in candidates:

            page_id = chunk["page_id"]

            if page_id in best_per_page:
                continue

            best_per_page[page_id] = {
                "page_id": page_id,
                "doc_id": chunk["doc_id"],
                "doc_name": chunk["doc_name"],
                "page_num": chunk["page_num"],
                "best_chunk_id": chunk["chunk_id"],
                "score": score,
            }

        ranked = list(best_per_page.values())

        for rank, record in enumerate(ranked, start=1):
            record["rank"] = rank

        if limit is not None:
            ranked = ranked[:limit]

        return ranked


def build_or_load_dense_index():

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(6)
    faiss.omp_set_num_threads(4)

    pages_hash = sha256_file(PAGES_PATH)

    if MANIFEST_PATH.exists():

        manifest = json.loads(
            MANIFEST_PATH.read_text(
                encoding="utf-8"
            )
        )

        expected = {
            "model_id": MODEL_ID,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "page_records_sha256": pages_hash,
        }

        for key, value in expected.items():

            if manifest.get(key) != value:
                raise RuntimeError(
                    f"Index configuration mismatch: {key}"
                )

        if (
            sha256_file(CHUNKS_PATH)
            != manifest["chunks_sha256"]
        ):
            raise RuntimeError("Chunk checksum mismatch")

        if (
            sha256_file(INDEX_PATH)
            != manifest["index_sha256"]
        ):
            raise RuntimeError("Index checksum mismatch")

        print("[CACHE] Loading existing validated index")

        model = load_model(
            manifest["model_revision"]
        )

        chunks = load_jsonl(CHUNKS_PATH)

        index = faiss.read_index(
            str(INDEX_PATH)
        )

        return DenseRetriever(
            model, index, chunks
        ), manifest

    revision = HfApi().model_info(
        MODEL_ID
    ).sha

    if not revision:
        raise RuntimeError(
            "Could not resolve the model revision"
        )

    model = load_model(revision)

    pages = load_jsonl(PAGES_PATH)

    print("\nCreating page-aware chunks...")

    chunks = chunk_pages(
        pages,
        model,
    )

    print(f"Source pages: {len(pages)}")
    print(f"Text chunks: {len(chunks)}")

    max_tokens = max(
        chunk["token_count"]
        for chunk in chunks
    )

    print(f"Maximum chunk tokens: {max_tokens}")

    print("\nGenerating normalized embeddings...")

    embeddings = model.encode(
        [
            chunk["indexed_text"]
            for chunk in chunks
        ],
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32,
    )

    if not np.isfinite(embeddings).all():
        raise RuntimeError(
            "Embeddings contain invalid values"
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1e-4,
    ):
        raise RuntimeError(
            "Embedding normalization failed"
        )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    faiss.write_index(
        index,
        str(INDEX_PATH),
    )

    with CHUNKS_PATH.open(
        "w",
        encoding="utf-8",
    ) as output:

        for chunk in chunks:

            output.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False,
                ) + "\n"
            )

    manifest = {
        "model_id": MODEL_ID,
        "model_revision": revision,
        "device": "cpu",
        "index_type": "IndexFlatIP",
        "embedding_dimension": dimension,
        "normalized_embeddings": True,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "maximum_chunk_tokens": max_tokens,
        "chunk_count": len(chunks),
        "page_count": len(pages),
        "page_aggregation": "maximum_chunk_score",
        "page_records_sha256": pages_hash,
        "chunks_sha256": sha256_file(CHUNKS_PATH),
        "index_sha256": sha256_file(INDEX_PATH),
    }

    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    print("\n[PASS] Dense index created")
    print(f"Embedding dimension: {dimension}")

    return DenseRetriever(
        model,
        index,
        chunks,
    ), manifest

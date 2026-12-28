"""Cross-encoder page reranking with raw relevance logits."""

import json
from pathlib import Path

import numpy as np
import torch

from huggingface_hub import HfApi
from sentence_transformers import CrossEncoder


ROOT = Path(__file__).resolve().parent.parent

MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CANDIDATE_DEPTH = 20
MAX_CHUNKS_PER_PAGE = 2
BATCH_SIZE = 16
MAX_LENGTH = 512

MANIFEST_PATH = (
    ROOT / "artifacts" / "indices" /
    "reranker_manifest.json"
)


def load_cross_encoder():

    settings = {
        "model_id": MODEL_ID,
        "candidate_depth": CANDIDATE_DEPTH,
        "max_chunks_per_page": MAX_CHUNKS_PER_PAGE,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "activation": "identity",
        "score_type": "raw_logit",
        "page_aggregation": "maximum_chunk_logit",
        "device": "cpu",
    }

    if MANIFEST_PATH.exists():

        manifest = json.loads(
            MANIFEST_PATH.read_text(
                encoding="utf-8"
            )
        )

        for key, value in settings.items():

            if manifest.get(key) != value:
                raise RuntimeError(
                    f"Reranker setting mismatch: {key}"
                )

        revision = manifest["model_revision"]

    else:

        revision = HfApi().model_info(
            MODEL_ID
        ).sha

        if not revision:
            raise RuntimeError(
                "Unable to resolve reranker revision"
            )

        manifest = {
            **settings,
            "model_revision": revision,
        }

    print(f"Loading reranker: {MODEL_ID}")
    print(f"Model revision: {revision}")

    model = CrossEncoder(
        MODEL_ID,
        revision=revision,
        device="cpu",
        max_length=MAX_LENGTH,
        activation_fn=torch.nn.Identity(),
        trust_remote_code=False,
    )

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=4),
        encoding="utf-8",
    )

    return model, manifest


class CrossEncoderRetriever:
    """Rerank a fixed hybrid candidate pool."""

    def __init__(
        self,
        hybrid_retriever,
        chunks,
        model,
    ):

        self.hybrid = hybrid_retriever

        self.chunk_lookup = {
            chunk["chunk_id"]: chunk
            for chunk in chunks
        }

        self.model = model

    def rank_pages(self, query, limit=None):

        candidates = self.hybrid.rank_pages(
            query,
            limit=CANDIDATE_DEPTH,
        )

        pairs = []
        pair_metadata = []

        for page in candidates:

            chunk_ids = page[
                "candidate_chunk_ids"
            ][:MAX_CHUNKS_PER_PAGE]

            for chunk_id in chunk_ids:

                chunk = self.chunk_lookup[chunk_id]

                if chunk["page_id"] != page["page_id"]:
                    raise RuntimeError(
                        "Candidate chunk-page mismatch"
                    )

                pairs.append((
                    query,
                    chunk["indexed_text"],
                ))

                pair_metadata.append({
                    "page_id": page["page_id"],
                    "chunk_id": chunk_id,
                })

        logits = self.model.predict(
            pairs,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            activation_fn=torch.nn.Identity(),
            apply_softmax=False,
            convert_to_numpy=True,
        )

        logits = np.asarray(
            logits,
            dtype=np.float32,
        ).reshape(-1)

        if len(logits) != len(pairs):
            raise RuntimeError(
                "Reranker output count mismatch"
            )

        if not np.isfinite(logits).all():
            raise RuntimeError(
                "Non-finite cross-encoder scores"
            )

        page_scores = {}

        for metadata, logit in zip(
            pair_metadata,
            logits,
        ):

            page_id = metadata["page_id"]

            page_scores.setdefault(
                page_id,
                [],
            ).append({
                "chunk_id": metadata["chunk_id"],
                "logit": float(logit),
            })

        reranked = []

        for candidate in candidates:

            page_id = candidate["page_id"]

            chunk_scores = sorted(
                page_scores[page_id],
                key=lambda row: (
                    -row["logit"],
                    row["chunk_id"],
                ),
            )

            best = chunk_scores[0]

            reranked.append({
                **candidate,
                "hybrid_rank": candidate["rank"],
                "hybrid_score": candidate["score"],
                "best_chunk_id": best["chunk_id"],
                "cross_encoder_logit": best["logit"],
                "chunk_logits": chunk_scores,
                "score": best["logit"],
            })

        reranked.sort(
            key=lambda row: (
                -row["score"],
                row["hybrid_rank"],
                row["page_id"],
            )
        )

        for rank, row in enumerate(
            reranked,
            start=1,
        ):
            row["rank"] = rank

        if limit is not None:
            reranked = reranked[:limit]

        return reranked

"""Sparse BM25 retrieval and reciprocal rank fusion."""

import re
import unicodedata

import numpy as np
from rank_bm25 import BM25Okapi


RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75


def technical_tokenize(text):
    """Preserve identifiers, register names and numeric specifications."""

    text = unicodedata.normalize(
        "NFKC",
        text,
    ).casefold()

    text = text.replace("\u03bc", "u")
    text = text.replace("\u2212", "-")

    primary = re.findall(
        r"[a-z0-9]+(?:[._/-][a-z0-9]+)*",
        text,
    )

    tokens = []

    for token in primary:

        tokens.append(token)

        if re.search(r"[._/-]", token):

            parts = re.split(
                r"[._/-]+",
                token,
            )

            tokens.extend(
                part
                for part in parts
                if part
            )

    return tokens


class SparseRetriever:
    """BM25 over the same page-aware chunks as dense retrieval."""

    def __init__(self, chunks):

        self.chunks = chunks

        corpus = [
            technical_tokenize(
                chunk["indexed_text"]
            )
            for chunk in chunks
        ]

        self.index = BM25Okapi(
            corpus,
            k1=BM25_K1,
            b=BM25_B,
        )

    def rank_pages(self, query, limit=None):

        tokens = technical_tokenize(query)

        scores = self.index.get_scores(
            tokens
        )

        if not np.isfinite(scores).all():
            raise RuntimeError(
                "Invalid BM25 retrieval scores"
            )

        order = sorted(
            range(len(self.chunks)),
            key=lambda index: (
                -float(scores[index]),
                self.chunks[index]["chunk_id"],
            ),
        )

        best_per_page = {}

        for index in order:

            chunk = self.chunks[index]
            page_id = chunk["page_id"]

            if page_id in best_per_page:
                continue

            best_per_page[page_id] = {
                "page_id": page_id,
                "doc_id": chunk["doc_id"],
                "doc_name": chunk["doc_name"],
                "page_num": chunk["page_num"],
                "best_chunk_id": chunk["chunk_id"],
                "score": float(scores[index]),
            }

        ranked = list(best_per_page.values())

        for rank, record in enumerate(
            ranked,
            start=1,
        ):
            record["rank"] = rank

        if limit is not None:
            ranked = ranked[:limit]

        return ranked


class HybridRetriever:
    """Fuse dense and sparse page rankings without mixing raw scores."""

    def __init__(
        self,
        dense_retriever,
        sparse_retriever,
        rrf_k=RRF_K,
    ):

        self.dense = dense_retriever
        self.sparse = sparse_retriever
        self.rrf_k = rrf_k

    def rank_pages(self, query, limit=None):

        dense_results = {
            row["page_id"]: row
            for row in self.dense.rank_pages(query)
        }

        sparse_results = {
            row["page_id"]: row
            for row in self.sparse.rank_pages(query)
        }

        page_ids = (
            set(dense_results)
            | set(sparse_results)
        )

        combined = []

        for page_id in page_ids:

            dense = dense_results.get(page_id)
            sparse = sparse_results.get(page_id)

            score = 0.0

            if dense is not None:
                score += (
                    1.0 /
                    (self.rrf_k + dense["rank"])
                )

            if sparse is not None:
                score += (
                    1.0 /
                    (self.rrf_k + sparse["rank"])
                )

            reference = (
                dense
                if dense is not None
                else sparse
            )

            chunk_ids = []

            for record in [dense, sparse]:

                if record is not None:

                    chunk_id = record["best_chunk_id"]

                    if chunk_id not in chunk_ids:
                        chunk_ids.append(chunk_id)

            combined.append({
                "page_id": page_id,
                "doc_id": reference["doc_id"],
                "doc_name": reference["doc_name"],
                "page_num": reference["page_num"],
                "score": score,
                "dense_rank": (
                    dense["rank"]
                    if dense is not None
                    else None
                ),
                "bm25_rank": (
                    sparse["rank"]
                    if sparse is not None
                    else None
                ),
                "dense_score": (
                    dense["score"]
                    if dense is not None
                    else None
                ),
                "bm25_score": (
                    sparse["score"]
                    if sparse is not None
                    else None
                ),
                "candidate_chunk_ids": chunk_ids,
                "best_chunk_id": chunk_ids[0],
            })

        combined.sort(
            key=lambda row: (
                -row["score"],
                row["page_id"],
            )
        )

        for rank, row in enumerate(
            combined,
            start=1,
        ):
            row["rank"] = rank

        if limit is not None:
            combined = combined[:limit]

        return combined

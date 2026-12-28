"""Project 2 - Environment validation."""

import sys
import platform
from importlib.metadata import version

import torch
import numpy as np
import faiss
import pymupdf
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


def main():
    print("=" * 60)
    print("PROJECT 2 - ENVIRONMENT VALIDATION")
    print("=" * 60)

    print(f"Python: {platform.python_version()}")
    print(f"Interpreter: {sys.executable}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    packages = [
        "torch",
        "sentence-transformers",
        "faiss-cpu",
        "rank-bm25",
        "PyMuPDF",
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "Pillow",
        "PyYAML",
        "tqdm",
        "pytest",
    ]

    print("\nPACKAGE VERSIONS")
    for package in packages:
        print(f"{package:<25} {version(package)}")

    print("\nFUNCTIONAL TESTS")

    assert torch.tensor([1, 2, 3]).sum().item() == 6
    print("[PASS] PyTorch")

    vectors = np.array(
        [[1.0, 0.0], [0.0, 1.0]],
        dtype=np.float32,
    )

    index = faiss.IndexFlatIP(2)
    index.add(vectors)

    scores, indices = index.search(vectors[:1], 1)

    assert indices[0, 0] == 0
    assert np.isclose(scores[0, 0], 1.0)
    print("[PASS] FAISS")

    corpus = [
        ["temperature", "sensor"],
        ["voltage", "regulator"],
        ["motor", "controller"],
    ]

    bm25 = BM25Okapi(corpus)
    assert np.argmax(bm25.get_scores(["temperature"])) == 0
    print("[PASS] BM25")

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), "Technical document test")

        assert "Technical document test" in page.get_text()
        assert page.get_pixmap().width > 0

    print("[PASS] PDF extraction and rendering")

    assert callable(SentenceTransformer)
    assert callable(CrossEncoder)

    print("[PASS] SentenceTransformer import")
    print("[PASS] CrossEncoder import")

    print("\n" + "=" * 60)
    print("ENVIRONMENT VALIDATION: PASS")
    print("=" * 60)


if __name__ == "__main__":
    main()

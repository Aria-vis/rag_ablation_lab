import importlib.metadata
import platform
import shutil

import datasets
import dotenv
import faiss
import matplotlib
import numpy as np
import pandas as pd
import pytest
import requests
import scipy
import sklearn
import torch
import tqdm
import yaml
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
PACKAGE_NAMES = [
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "torch",
    "sentence-transformers",
    "faiss-cpu",
    "rank_bm25",
    "datasets",
    "requests",
    "pyyaml",
    "tqdm",
    "matplotlib",
    "python-dotenv",
    "pytest",
    "ruff",
]


def print_versions() -> None:
    """Print Python and installed dependency versions."""
    print(f"python: {platform.python_version()}")
    for package_name in PACKAGE_NAMES:
        version = importlib.metadata.version(package_name)
        print(f"{package_name}: {version}")
    print(f"cuda_available: {torch.cuda.is_available()}")
    print(f"ruff_path: {shutil.which('ruff')}")


def run_smoke_checks() -> None:
    """Verify embedding inference, FAISS search, and BM25 scoring."""
    extra_modules = (datasets, dotenv, matplotlib, pd, pytest, requests, scipy, sklearn, tqdm, yaml)
    print(f"imported_extra_modules: {len(extra_modules)}")

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    query_vector = model.encode(
        ["Represent this sentence for searching relevant passages: What causes muscle soreness?"],
        normalize_embeddings=True,
    )
    query_vector = np.ascontiguousarray(query_vector, dtype="float32")
    vector_dim = query_vector.shape[1]

    rng = np.random.default_rng(42)
    doc_vectors = rng.standard_normal((3, vector_dim)).astype("float32")
    doc_vectors[0] = query_vector[0]
    faiss.normalize_L2(doc_vectors)

    index = faiss.IndexFlatIP(vector_dim)
    index.add(doc_vectors)
    scores, indices = index.search(query_vector, 3)
    print(f"embedding_dim: {vector_dim}")
    print(f"faiss_top_indices: {indices[0].tolist()}")
    print(f"faiss_top_scores: {[round(float(score), 4) for score in scores[0]]}")

    tokenized_docs = [
        ["muscle", "soreness", "after", "exercise"],
        ["python", "virtual", "environment", "setup"],
        ["vector", "search", "with", "faiss"],
    ]
    bm25 = BM25Okapi(tokenized_docs)
    bm25_scores = bm25.get_scores(["muscle", "exercise"])
    print(f"bm25_scores: {[round(float(score), 4) for score in bm25_scores]}")
    print("env check passed")


def main() -> None:
    print_versions()
    run_smoke_checks()


if __name__ == "__main__":
    main()

import importlib
import importlib.metadata
import platform
import shutil
from pathlib import Path

import faiss
import numpy as np
import yaml
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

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
REQUIRED_MODULES = (
    "datasets",
    "dotenv",
    "matplotlib",
    "pandas",
    "pytest",
    "requests",
    "scipy",
    "sklearn",
    "tqdm",
    "yaml",
)


def print_versions() -> None:
    print(f"python: {platform.python_version()}")
    for package_name in PACKAGE_NAMES:
        version = importlib.metadata.version(package_name)
        print(f"{package_name}: {version}")
    print(f"ruff_path: {shutil.which('ruff')}")


def load_env_check_config(config_path: Path = Path("configs/default.yaml")) -> tuple[str, str]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return str(config["embedding_model_name"]), str(config.get("query_prefix", ""))


def run_smoke_checks() -> None:
    imported = [importlib.import_module(name) for name in REQUIRED_MODULES]
    print(f"imported_required_modules: {len(imported)}")

    embedding_model_name, query_prefix = load_env_check_config()
    model = SentenceTransformer(embedding_model_name)
    print(f"embedding_device: {model.device}")
    query_vector = model.encode(
        [f"{query_prefix}What causes muscle soreness?"],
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

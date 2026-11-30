import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

LOADED_MODELS: dict[str, SentenceTransformer] = {}


def load_embedding_model(model_name: str) -> SentenceTransformer:
    """Load and reuse a SentenceTransformer model by name."""
    if model_name not in LOADED_MODELS:
        LOADED_MODELS[model_name] = SentenceTransformer(model_name)
    return LOADED_MODELS[model_name]


def sanitize_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")


def encode_texts(
    texts: list[str], model_name: str, batch_size: int = 32, show_progress: bool = False
) -> np.ndarray:
    """Encode texts into L2-normalized float32 embeddings."""
    model = load_embedding_model(model_name)
    if not texts:
        dim = model.get_sentence_embedding_dimension() or 0
        return np.empty((0, dim), dtype="float32")

    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
    )
    return np.ascontiguousarray(vectors, dtype="float32")


def encode_query(query_text: str, config: dict) -> np.ndarray:
    """Encode one query using the configured query prefix."""
    prefix = config.get("query_prefix", "")
    model_name = config["embedding_model_name"]
    return encode_texts([f"{prefix}{query_text}"], model_name, batch_size=1, show_progress=False)


def build_cache_stem(
    model_name: str, dataset_name: str, corpus_size: int, cache_tag: str = ""
) -> str:
    safe_model = sanitize_name(model_name)
    safe_dataset = sanitize_name(dataset_name)
    if cache_tag:
        safe_tag = sanitize_name(cache_tag)
        return f"{safe_model}__{safe_dataset}__{safe_tag}__n{corpus_size}"
    return f"{safe_model}__{safe_dataset}__n{corpus_size}"


def get_or_build_embeddings(
    doc_ids: list[str],
    texts: list[str],
    config: dict,
    cache_tag: str = "",
    batch_size: int = 32,
) -> np.ndarray:
    """Load cached embeddings or encode texts and save them to disk."""
    model_name = config["embedding_model_name"]
    dataset_name = str(config.get("dataset_name", "unknown"))
    cache_dir = Path(config.get("cache_dir", "cache")) / "embeddings"
    cache_dir.mkdir(parents=True, exist_ok=True)

    stem = build_cache_stem(model_name, dataset_name, len(doc_ids), cache_tag=cache_tag)
    vec_path = cache_dir / f"{stem}.npy"
    ids_path = cache_dir / f"{stem}_doc_ids.json"

    if vec_path.exists() and ids_path.exists():
        cached_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        if cached_ids == doc_ids:
            embeddings = np.load(vec_path, allow_pickle=False)
            return np.ascontiguousarray(embeddings, dtype="float32")

    embeddings = encode_texts(texts, model_name, batch_size=batch_size, show_progress=True)
    np.save(vec_path, embeddings, allow_pickle=False)
    ids_path.write_text(json.dumps(doc_ids), encoding="utf-8")
    return embeddings

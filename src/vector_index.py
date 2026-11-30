import faiss
import numpy as np


def build_vector_index(doc_ids: list[str], embeddings: np.ndarray) -> dict:
    """Create a FAISS IndexFlatIP index paired with ordered doc IDs."""
    if len(doc_ids) != embeddings.shape[0]:
        raise ValueError("doc_ids length must match embeddings row count.")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    vector_index = {"index": index, "doc_ids": []}
    add_to_vector_index(vector_index, doc_ids, embeddings)
    return vector_index


def add_to_vector_index(vector_index: dict, doc_ids: list[str], embeddings: np.ndarray) -> None:
    """Add normalized float32 vectors and matching doc IDs to an index."""
    if not doc_ids:
        return
    if len(doc_ids) != embeddings.shape[0]:
        raise ValueError("doc_ids length must match embeddings row count.")

    vectors = np.ascontiguousarray(embeddings, dtype="float32")
    vector_index["index"].add(vectors)
    vector_index["doc_ids"].extend(doc_ids)


def search_vector_index(
    vector_index: dict, query_vector: np.ndarray, top_k: int
) -> list[tuple[str, float]]:
    """Search a FAISS IndexFlatIP index and return ranked (doc_id, score) pairs."""
    doc_ids = vector_index["doc_ids"]
    if top_k <= 0 or not doc_ids:
        return []

    limit = min(top_k, len(doc_ids))
    query_array = np.ascontiguousarray(query_vector, dtype="float32")
    if query_array.ndim == 1:
        query_array = query_array.reshape(1, -1)

    scores, indices = vector_index["index"].search(query_array, limit)
    hits: list[tuple[str, float]] = []
    for idx, score in zip(indices[0], scores[0]):
        if idx >= 0:
            hits.append((doc_ids[int(idx)], float(score)))
    return hits

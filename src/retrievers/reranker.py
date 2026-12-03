from sentence_transformers import CrossEncoder

from src.retrievers.dense import build_dense_retriever
from src.retrievers.hybrid import build_hybrid_rrf_retriever

LOADED_RERANKERS: dict[str, CrossEncoder] = {}


def load_cross_encoder(model_name: str) -> CrossEncoder:
    """Load and reuse a CrossEncoder model by name."""
    if model_name not in LOADED_RERANKERS:
        LOADED_RERANKERS[model_name] = CrossEncoder(model_name)
    return LOADED_RERANKERS[model_name]


def wrap_with_reranker(base_retrieve, corpus: dict[str, str], config: dict):
    """Wrap a base retriever to rerank its top candidate_count docs."""
    model_name = config["reranker_model_name"]
    candidate_count = int(config.get("candidate_count", 50))
    cross_encoder = load_cross_encoder(model_name)

    def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []

        fetch_k = max(top_k, candidate_count)
        base_hits = base_retrieve(query_text, fetch_k)
        if not base_hits:
            return []

        head_hits = base_hits[:candidate_count]
        tail_hits = base_hits[candidate_count:]

        pairs = [(query_text, corpus[doc_id]) for doc_id, score in head_hits]
        scores = cross_encoder.predict(pairs, batch_size=32, show_progress_bar=False)

        scored_head = [
            (doc_id, float(score), idx)
            for idx, ((doc_id, base_score), score) in enumerate(zip(head_hits, scores))
        ]
        scored_head.sort(key=lambda item: (-item[1], item[2], item[0]))
        reranked = [(doc_id, score) for doc_id, score, idx in scored_head]

        if tail_hits and len(reranked) < top_k:
            # Keep unreranked tail candidates below the lowest cross-encoder score for recall@100.
            floor_score = reranked[-1][1] - 1.0
            for offset, (doc_id, base_score) in enumerate(tail_hits):
                reranked.append((doc_id, floor_score - offset * 1e-4))

        return reranked[:top_k]

    return retrieve


def build_dense_rerank_retriever(corpus: dict[str, str], config: dict):
    """Build a retriever that reranks dense top candidates with a cross-encoder."""
    base_retrieve = build_dense_retriever(corpus, config)
    return wrap_with_reranker(base_retrieve, corpus, config)


def build_hybrid_rerank_retriever(corpus: dict[str, str], config: dict):
    """Build a retriever that reranks hybrid RRF top candidates with a cross-encoder."""
    base_retrieve = build_hybrid_rrf_retriever(corpus, config)
    return wrap_with_reranker(base_retrieve, corpus, config)

from src.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from src.query_rewriting import decompose_question, dedupe_queries
from src.retrievers.dense import build_dense_retriever


def build_decomposition_retriever(corpus: dict[str, str], config: dict):
    """Build a decomposition retriever merging original and sub-question results with RRF."""
    dense_retrieve = build_dense_retriever(corpus, config)
    rrf_k = int(config.get("rrf_k", DEFAULT_RRF_K))

    def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []

        sub_questions = decompose_question(query_text, config)
        all_queries = dedupe_queries(query_text, sub_questions)
        pool_k = max(100, top_k)
        ranked_lists = [dense_retrieve(query, pool_k) for query in all_queries]
        return reciprocal_rank_fusion(ranked_lists, rrf_k=rrf_k)[:top_k]

    return retrieve

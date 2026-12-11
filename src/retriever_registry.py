from src.retrievers.bm25 import build_bm25_retriever
from src.retrievers.decomposition import build_decomposition_retriever
from src.retrievers.dense import build_dense_retriever
from src.retrievers.hybrid import build_hybrid_rrf_retriever
from src.retrievers.hyde import build_hyde_retriever
from src.retrievers.multi_query import build_multi_query_retriever
from src.retrievers.rag_fusion import build_rag_fusion_retriever
from src.retrievers.raptor import build_raptor_retriever
from src.retrievers.reranker import (
    build_dense_rerank_retriever,
    build_hybrid_rerank_retriever,
)
from src.retrievers.step_back import build_step_back_retriever

RETRIEVER_BUILDERS = {
    "dense": build_dense_retriever,
    "bm25": build_bm25_retriever,
    "hybrid_rrf": build_hybrid_rrf_retriever,
    "dense_rerank": build_dense_rerank_retriever,
    "hybrid_rerank": build_hybrid_rerank_retriever,
    "multi_query": build_multi_query_retriever,
    "rag_fusion": build_rag_fusion_retriever,
    "hyde": build_hyde_retriever,
    "step_back": build_step_back_retriever,
    "decomposition": build_decomposition_retriever,
    "raptor": build_raptor_retriever,
}


def get_retriever_builder(retriever_name: str):
    """Look up a retriever builder function by registered name."""
    if retriever_name not in RETRIEVER_BUILDERS:
        available = ", ".join(RETRIEVER_BUILDERS.keys())
        raise ValueError(f"Unknown retriever '{retriever_name}'. Available: {available}")
    return RETRIEVER_BUILDERS[retriever_name]

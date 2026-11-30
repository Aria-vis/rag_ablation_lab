from src.retrievers.bm25 import build_bm25_retriever
from src.retrievers.dense import build_dense_retriever

RETRIEVER_BUILDERS = {
    "dense": build_dense_retriever,
    "bm25": build_bm25_retriever,
}

def get_retriever_builder(retriever_name: str):
    """Look up a retriever builder function by registered name."""
    if retriever_name not in RETRIEVER_BUILDERS:
        available = ", ".join(RETRIEVER_BUILDERS.keys())
        raise ValueError(f"Unknown retriever '{retriever_name}'. Available: {available}")
    return RETRIEVER_BUILDERS[retriever_name]
import numpy as np

from src.embedder import encode_query, get_or_build_embeddings
from src.raptor_tree import get_or_build_raptor_tree
from src.vector_index import (
    add_to_vector_index,
    build_vector_index,
    search_vector_index,
)


def collect_descendant_leaves(
    nodes: dict[str, dict], node_id: str, memo: dict[str, list[str]]
) -> list[str]:
    if node_id in memo:
        return memo[node_id]

    node = nodes[node_id]
    if int(node["level"]) == 0:
        memo[node_id] = [node_id]
        return memo[node_id]

    leaves: list[str] = []
    seen: set[str] = set()
    for child_id in node.get("child_ids", []):
        for leaf_id in collect_descendant_leaves(nodes, child_id, memo):
            if leaf_id not in seen:
                seen.add(leaf_id)
                leaves.append(leaf_id)

    memo[node_id] = leaves
    return leaves


def build_raptor_index_state(corpus: dict[str, str], config: dict) -> dict:
    tree = get_or_build_raptor_tree(corpus, config)
    nodes = tree["nodes"]
    leaf_ids = list(tree["leaf_ids"])
    summary_ids = [nid for nid, node in nodes.items() if int(node["level"]) > 0]

    leaf_texts = [nodes[nid]["text"] for nid in leaf_ids]
    leaf_vectors = get_or_build_embeddings(leaf_ids, leaf_texts, config)
    vector_index = build_vector_index(leaf_ids, leaf_vectors)

    if summary_ids:
        summary_texts = [nodes[nid]["text"] for nid in summary_ids]
        summary_vectors = get_or_build_embeddings(
            summary_ids, summary_texts, config, cache_tag="raptor_summaries"
        )
        add_to_vector_index(vector_index, summary_ids, summary_vectors)

    memo: dict[str, list[str]] = {}
    descendants_by_node = {nid: collect_descendant_leaves(nodes, nid, memo) for nid in summary_ids}
    leaf_row_by_id = {doc_id: idx for idx, doc_id in enumerate(leaf_ids)}
    return {
        "vector_index": vector_index,
        "leaf_ids": leaf_ids,
        "leaf_vectors": leaf_vectors,
        "leaf_row_by_id": leaf_row_by_id,
        "descendants_by_node": descendants_by_node,
    }


def expand_node_hits(
    node_hits: list[tuple[str, float]],
    query_vector: np.ndarray,
    state: dict,
    top_k: int,
) -> list[tuple[str, float]]:
    leaf_scores = state["leaf_vectors"] @ query_vector[0]
    leaf_row_by_id = state["leaf_row_by_id"]
    descendants_by_node = state["descendants_by_node"]

    ranked: list[tuple[str, float]] = []
    seen: set[str] = set()
    for node_id, node_score in node_hits:
        if node_id in leaf_row_by_id:
            candidate_leaves = [node_id]
        else:
            descendants = descendants_by_node.get(node_id, [])
            candidate_leaves = sorted(
                descendants,
                key=lambda doc_id: (-float(leaf_scores[leaf_row_by_id[doc_id]]), doc_id),
            )

        for doc_id in candidate_leaves:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            ranked.append((doc_id, float(node_score)))
            if len(ranked) >= top_k:
                return ranked
    return ranked


def build_raptor_retriever(corpus: dict[str, str], config: dict):
    """Build a collapsed-tree RAPTOR retriever over leaves and cluster summaries."""
    if not corpus:
        return lambda query_text, top_k: []

    state = build_raptor_index_state(corpus, config)
    total_nodes = len(state["vector_index"]["doc_ids"])

    def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []

        query_vector = encode_query(query_text, config)
        pool_k = min(total_nodes, max(top_k * 3, 200))
        node_hits = search_vector_index(state["vector_index"], query_vector, pool_k)
        ranked = expand_node_hits(node_hits, query_vector, state, top_k)

        target_count = min(top_k, len(state["leaf_ids"]))
        if len(ranked) < target_count and pool_k < total_nodes:
            node_hits = search_vector_index(state["vector_index"], query_vector, total_nodes)
            ranked = expand_node_hits(node_hits, query_vector, state, top_k)
        return ranked

    return retrieve

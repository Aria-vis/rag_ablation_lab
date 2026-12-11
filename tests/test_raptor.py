import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retriever_registry import get_retriever_builder
from src.retrievers import raptor


def test_raptor_expands_summary_descendants_ordered_by_query_similarity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_tree = {
        "leaf_ids": ["d1", "d2", "d3"],
        "nodes": {
            "d1": {"node_id": "d1", "level": 0, "text": "doc 1", "child_ids": []},
            "d2": {"node_id": "d2", "level": 0, "text": "doc 2", "child_ids": []},
            "d3": {"node_id": "d3", "level": 0, "text": "doc 3", "child_ids": []},
            "raptor_l1_c0": {
                "node_id": "raptor_l1_c0",
                "level": 1,
                "text": "summary",
                "child_ids": ["d1", "d2"],
            },
        },
    }
    leaf_vectors = np.array([[1.0, 0.0], [0.2, 0.98], [0.0, 1.0]], dtype="float32")
    summary_vectors = np.array([[0.6, 0.8]], dtype="float32")

    def fake_embeddings(ids: list[str], texts: list[str], cfg: dict, cache_tag: str = ""):
        return summary_vectors if cache_tag == "raptor_summaries" else leaf_vectors

    monkeypatch.setattr(raptor, "get_or_build_raptor_tree", lambda corpus, cfg: fake_tree)
    monkeypatch.setattr(raptor, "get_or_build_embeddings", fake_embeddings)
    monkeypatch.setattr(
        raptor, "encode_query", lambda query_text, cfg: np.array([[0.0, 1.0]], dtype="float32")
    )

    retrieve = raptor.build_raptor_retriever({"d1": "a", "d2": "b", "d3": "c"}, {})
    hits = retrieve("some query", top_k=3)

    assert [doc_id for doc_id, score in hits] == ["d3", "d2", "d1"]
    assert retrieve("some query", top_k=0) == []


def test_raptor_deduplicates_across_summary_and_direct_leaf_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_tree = {
        "leaf_ids": ["d1", "d2"],
        "nodes": {
            "d1": {"node_id": "d1", "level": 0, "text": "doc 1", "child_ids": []},
            "d2": {"node_id": "d2", "level": 0, "text": "doc 2", "child_ids": []},
            "raptor_l1_c0": {
                "node_id": "raptor_l1_c0",
                "level": 1,
                "text": "summary",
                "child_ids": ["d1", "d2"],
            },
        },
    }
    leaf_vectors = np.array([[0.1, 0.995], [0.9, 0.436]], dtype="float32")
    summary_vectors = np.array([[0.6, 0.8]], dtype="float32")

    def fake_embeddings(ids: list[str], texts: list[str], cfg: dict, cache_tag: str = ""):
        return summary_vectors if cache_tag == "raptor_summaries" else leaf_vectors

    monkeypatch.setattr(raptor, "get_or_build_raptor_tree", lambda corpus, cfg: fake_tree)
    monkeypatch.setattr(raptor, "get_or_build_embeddings", fake_embeddings)
    monkeypatch.setattr(
        raptor, "encode_query", lambda query_text, cfg: np.array([[1.0, 0.0]], dtype="float32")
    )

    retrieve = raptor.build_raptor_retriever({"d1": "a", "d2": "b"}, {})
    hits = retrieve("query", top_k=2)

    assert [doc_id for doc_id, score in hits] == ["d2", "d1"]
    assert hits[0][1] == pytest.approx(0.9, abs=1e-3)
    assert hits[1][1] == pytest.approx(0.6, abs=1e-3)


def test_raptor_is_registered_in_retriever_registry() -> None:
    assert get_retriever_builder("raptor") is raptor.build_raptor_retriever

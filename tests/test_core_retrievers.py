from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src import embedder
from src.llm_client import record_llm_fallback, reset_call_stats
from src.retrievers import bm25, hybrid, hyde, reranker


def test_bm25_retriever_ranks_keywords_and_handles_empty_corpus() -> None:
    empty_retrieve = bm25.build_bm25_retriever({}, {})
    assert empty_retrieve("anything", top_k=5) == []

    corpus = {
        "d1": "vitamin d deficiency causes bone pain",
        "d2": "python virtual environment instructions",
        "d3": "bone mineral density and vitamin intake",
    }
    retrieve = bm25.build_bm25_retriever(corpus, {})
    assert retrieve("vitamin", top_k=0) == []

    hits = retrieve("vitamin bone", top_k=2)
    assert [doc_id for doc_id, score in hits] == ["d1", "d3"]
    assert hits[0][1] >= hits[1][1]


def test_hybrid_rrf_merges_dense_and_bm25_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_pools: list[tuple[str, int]] = []

    def fake_dense(corpus: dict[str, str], config: dict):
        def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
            seen_pools.append(("dense", top_k))
            return [("d1", 0.9), ("d2", 0.8), ("d3", 0.7)]

        return retrieve

    def fake_bm25(corpus: dict[str, str], config: dict):
        def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
            seen_pools.append(("bm25", top_k))
            return [("d2", 12.0), ("d4", 8.0), ("d1", 4.0)]

        return retrieve

    monkeypatch.setattr(hybrid, "build_dense_retriever", fake_dense)
    monkeypatch.setattr(hybrid, "build_bm25_retriever", fake_bm25)

    retrieve = hybrid.build_hybrid_rrf_retriever({"d1": "a"}, {"rrf_k": 60})
    assert retrieve("q", top_k=0) == []
    hits = retrieve("q", top_k=3)
    assert seen_pools == [("dense", 100), ("bm25", 100)]
    assert [doc_id for doc_id, score in hits] == ["d2", "d1", "d4"]


def test_wrap_with_reranker_preserves_tail_below_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_predict(pairs, batch_size: int = 32, show_progress_bar: bool = False):
        assert pairs == [("q", "doc one"), ("q", "doc two")]
        return [-5.0, 2.0]

    monkeypatch.setattr(
        reranker, "load_cross_encoder", lambda name: SimpleNamespace(predict=fake_predict)
    )
    corpus = {"d1": "doc one", "d2": "doc two", "d3": "doc three", "d4": "doc four"}
    base_hits = [("d1", 0.9), ("d2", 0.8), ("d3", 0.7), ("d4", 0.6)]

    retrieve = reranker.wrap_with_reranker(
        lambda q, k: base_hits[:k],
        corpus,
        {"reranker_model_name": "fake-ce", "candidate_count": 2},
    )
    assert retrieve("q", top_k=0) == []

    hits = retrieve("q", top_k=5)
    assert [doc_id for doc_id, score in hits] == ["d2", "d1", "d3", "d4"]
    assert hits[0][1] == pytest.approx(2.0)
    assert hits[1][1] == pytest.approx(-5.0)
    assert hits[2][1] == pytest.approx(-6.0)
    assert hits[3][1] == pytest.approx(-6.0001)
    assert hits[1][1] > hits[2][1] > hits[3][1]


def test_hyde_embeds_passage_without_prefix_and_falls_back_to_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_index = {"doc_ids": ["d1"], "vectors": np.ones((1, 2), dtype="float32")}
    calls: list[tuple[str, str]] = []

    monkeypatch.setattr(hyde, "build_corpus_vector_index", lambda c, cfg: fake_index)
    monkeypatch.setattr(
        hyde,
        "encode_texts",
        lambda texts, model_name, batch_size=1, show_progress=False: (
            calls.append(("passage", texts[0])) or np.array([[1.0, 0.0]], dtype="float32")
        ),
    )
    monkeypatch.setattr(
        hyde,
        "encode_query",
        lambda query_text, cfg: (
            calls.append(("query", query_text)) or np.array([[0.0, 1.0]], dtype="float32")
        ),
    )
    monkeypatch.setattr(
        hyde,
        "search_vector_index",
        lambda idx, vec, k: [("d1", 1.0)] if vec[0, 0] > 0.5 else [("d2", 0.5)],
    )

    reset_call_stats()
    monkeypatch.setattr(hyde, "generate_hypothetical_passage", lambda q, cfg: "synthetic passage")
    retrieve = hyde.build_hyde_retriever({"d1": "a", "d2": "b"}, {"embedding_model_name": "m"})
    assert retrieve("orig q", top_k=1) == [("d1", 1.0)]

    def failing_passage(query_text: str, config: dict) -> str:
        record_llm_fallback()
        return query_text

    reset_call_stats()
    monkeypatch.setattr(hyde, "generate_hypothetical_passage", failing_passage)
    assert retrieve("orig q", top_k=1) == [("d2", 0.5)]
    assert calls == [("passage", "synthetic passage"), ("query", "orig q")]


def test_get_or_build_embeddings_invalidates_when_text_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encode_calls = 0

    def fake_encode(
        texts: list[str], model_name: str, batch_size: int = 32, show_progress: bool = False
    ):
        nonlocal encode_calls
        encode_calls += 1
        return np.full((len(texts), 2), float(encode_calls), dtype="float32")

    monkeypatch.setattr(embedder, "encode_texts", fake_encode)
    cfg = {"embedding_model_name": "m", "dataset_name": "toy", "cache_dir": str(tmp_path)}

    first = embedder.get_or_build_embeddings(["d1"], ["alpha"], cfg)
    second = embedder.get_or_build_embeddings(["d1"], ["alpha"], cfg)
    third = embedder.get_or_build_embeddings(["d1"], ["beta"], cfg)
    assert encode_calls == 2
    assert first[0, 0] == second[0, 0] == 1.0
    assert third[0, 0] == 2.0

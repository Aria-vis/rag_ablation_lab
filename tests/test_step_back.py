import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import llm_client, query_rewriting
from src.retriever_registry import get_retriever_builder
from src.retrievers import step_back


def test_step_back_merges_original_and_general_question_with_rrf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_queries: list[str] = []

    def fake_dense_builder(corpus: dict[str, str], config: dict):
        def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
            observed_queries.append(query_text)
            if query_text == "original question":
                return [("d1", 0.9), ("d2", 0.8)]
            return [("d2", 0.95), ("d3", 0.7)]

        return retrieve

    monkeypatch.setattr(step_back, "build_dense_retriever", fake_dense_builder)
    monkeypatch.setattr(
        step_back, "generate_step_back_question", lambda query_text, config: "broader question"
    )

    retrieve = step_back.build_step_back_retriever({"d1": "a", "d2": "b", "d3": "c"}, {"rrf_k": 60})
    hits = retrieve("original question", top_k=3)

    assert observed_queries == ["original question", "broader question"]
    assert [doc_id for doc_id, score in hits] == ["d2", "d1", "d3"]
    assert hits[0][1] == pytest.approx(1.0 / 62.0 + 1.0 / 61.0)
    assert retrieve("original question", top_k=0) == []


def test_step_back_dedupes_when_generation_falls_back_to_original(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_queries: list[str] = []

    def fake_dense_builder(corpus: dict[str, str], config: dict):
        def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
            observed_queries.append(query_text)
            return [("d1", 0.9), ("d2", 0.5)]

        return retrieve

    monkeypatch.setattr(step_back, "build_dense_retriever", fake_dense_builder)
    monkeypatch.setattr(
        step_back, "generate_step_back_question", lambda query_text, config: query_text
    )

    retrieve = step_back.build_step_back_retriever({"d1": "a", "d2": "b"}, {"rrf_k": 60})
    hits = retrieve("same query", top_k=2)

    assert observed_queries == ["same query"]
    assert [doc_id for doc_id, score in hits] == ["d1", "d2"]


def test_generate_step_back_question_strips_preamble_and_counts_empty_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm_client.reset_call_stats()
    monkeypatch.setattr(
        query_rewriting,
        "generate_text",
        lambda prompt, config: "Sure, here is a general question:\nGeneral question: What is X?",
    )
    cleaned = query_rewriting.generate_step_back_question("Does X cause Y?", {})
    assert cleaned == "What is X?"
    assert llm_client.get_call_stats()["llm_fallbacks"] == 0

    llm_client.reset_call_stats()
    monkeypatch.setattr(
        query_rewriting, "generate_text", lambda prompt, config: "General question:"
    )
    fallback = query_rewriting.generate_step_back_question("Does X cause Y?", {})
    assert fallback == "Does X cause Y?"
    assert llm_client.get_call_stats()["llm_fallbacks"] == 1


def test_step_back_is_registered_in_retriever_registry() -> None:
    assert get_retriever_builder("step_back") is step_back.build_step_back_retriever

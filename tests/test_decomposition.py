import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import llm_client, query_rewriting
from src.retriever_registry import get_retriever_builder
from src.retrievers import decomposition


def test_decomposition_merges_original_and_subquestions_with_rrf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_queries: list[str] = []

    def fake_dense_builder(corpus: dict[str, str], config: dict):
        def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
            observed_queries.append(query_text)
            if query_text == "multi part question":
                return [("d1", 0.9), ("d2", 0.7)]
            if query_text == "sub one":
                return [("d2", 0.95), ("d3", 0.6)]
            return [("d2", 0.8), ("d4", 0.5)]

        return retrieve

    monkeypatch.setattr(decomposition, "build_dense_retriever", fake_dense_builder)
    monkeypatch.setattr(
        decomposition,
        "decompose_question",
        lambda query_text, config: ["sub one", "sub two", "multi part question"],
    )

    retrieve = decomposition.build_decomposition_retriever(
        {"d1": "a", "d2": "b", "d3": "c", "d4": "d"}, {"rrf_k": 60}
    )
    hits = retrieve("multi part question", top_k=4)

    assert observed_queries == ["multi part question", "sub one", "sub two"]
    assert hits[0][0] == "d2"
    assert hits[0][1] == pytest.approx(1.0 / 62.0 + 1.0 / 61.0 + 1.0 / 61.0)
    assert retrieve("multi part question", top_k=0) == []


def test_decomposition_handles_unchanged_simple_question_without_duplicate_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_queries: list[str] = []

    def fake_dense_builder(corpus: dict[str, str], config: dict):
        def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
            observed_queries.append(query_text)
            return [("d1", 0.88), ("d2", 0.4)]

        return retrieve

    monkeypatch.setattr(decomposition, "build_dense_retriever", fake_dense_builder)
    monkeypatch.setattr(
        decomposition, "decompose_question", lambda query_text, config: [query_text]
    )

    retrieve = decomposition.build_decomposition_retriever({"d1": "a", "d2": "b"}, {"rrf_k": 60})
    hits = retrieve("simple query", top_k=2)

    assert observed_queries == ["simple query"]
    assert [doc_id for doc_id, score in hits] == ["d1", "d2"]


def test_decompose_question_parses_subquestions_and_handles_empty_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm_client.reset_call_stats()
    monkeypatch.setattr(
        query_rewriting,
        "generate_text",
        lambda prompt, config: (
            "Here are the sub-questions:\n"
            "1. Sub-question 1: Who discovered X?\n"
            "- Subquestion 2: Where is Y?\n"
            "3. When did Z occur?\n"
            "4. Fourth fact?\n"
            "5. Extra ignored fifth fact?"
        ),
    )
    sub_questions = query_rewriting.decompose_question("Who discovered X and where is Y?", {})
    assert sub_questions == [
        "Who discovered X?",
        "Where is Y?",
        "When did Z occur?",
        "Fourth fact?",
    ]
    assert llm_client.get_call_stats()["llm_fallbacks"] == 0

    llm_client.reset_call_stats()
    monkeypatch.setattr(query_rewriting, "generate_text", lambda prompt, config: "```")
    fallback = query_rewriting.decompose_question("Original query?", {})
    assert fallback == ["Original query?"]
    assert llm_client.get_call_stats()["llm_fallbacks"] == 1


def test_decomposition_is_registered_in_retriever_registry() -> None:
    assert get_retriever_builder("decomposition") is decomposition.build_decomposition_retriever

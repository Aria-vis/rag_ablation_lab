import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.slice_analysis import (
    analyze_dataset_slices,
    assign_tercile_slices,
    build_dataset_slices,
    compute_best_lexical_overlap,
    compute_dataset_query_stats,
    compute_lexical_slice_comparisons,
)
from src.data_loader import load_beir_dataset


def write_jsonl(path: Path, records: list[dict]) -> None:
    lines = [json.dumps(record) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_compute_best_lexical_overlap_uses_best_relevant_doc() -> None:
    corpus = {
        "d1": "alpha beta",
        "d2": "alpha beta gamma delta",
        "d3": "unrelated text",
    }
    qrels = {"d1": 1, "d2": 1, "d3": 0}
    overlap = compute_best_lexical_overlap("Alpha, beta, gamma?", qrels, corpus)
    assert overlap == pytest.approx(1.0)
    assert compute_best_lexical_overlap("", qrels, corpus) == 0.0


def test_assign_tercile_slices_keeps_equal_values_together() -> None:
    values_by_query = {
        "q1": 0.0,
        "q2": 0.25,
        "q3": 0.5,
        "q4": 0.5,
        "q5": 1.0,
        "q6": 1.0,
        "q7": 1.0,
    }
    assignments = assign_tercile_slices(
        values_by_query, ("low", "medium", "high"), is_integer=False
    )
    assert assignments["q3"][0] == assignments["q4"][0] == "medium"
    assert assignments["q5"][0] == assignments["q6"][0] == assignments["q7"][0] == "high"
    assert {assignments[qid][0] for qid in values_by_query} == {"low", "medium", "high"}


def build_toy_slice_fixture(tmp_path: Path) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    dataset_dir = data_dir / "toy"
    (dataset_dir / "qrels").mkdir(parents=True)
    tables_dir = tmp_path / "results" / "tables"
    tables_dir.mkdir(parents=True)

    write_jsonl(
        dataset_dir / "corpus.jsonl",
        [
            {"_id": "d1", "title": "", "text": "one two three four"},
            {"_id": "d2", "title": "", "text": "five six"},
            {"_id": "d3", "title": "", "text": "unrelated body"},
        ],
    )
    write_jsonl(
        dataset_dir / "queries.jsonl",
        [
            {"_id": "q1", "text": "one two"},
            {"_id": "q2", "text": "one five nine"},
            {"_id": "q3", "text": "alpha beta gamma delta"},
            {"_id": "q4", "text": "one eight nine ten eleven"},
        ],
    )
    qrels_text = (
        "query-id\tcorpus-id\tscore\nq1\td1\t1\nq2\td1\t1\nq2\td2\t1\nq3\td3\t1\nq4\td1\t1\n"
    )
    (dataset_dir / "qrels" / "test.tsv").write_text(qrels_text, encoding="utf-8")
    (dataset_dir / "question_types.json").write_text(
        json.dumps({"q1": "bridge", "q2": "bridge", "q3": "comparison", "q4": "comparison"}),
        encoding="utf-8",
    )
    per_query_df = pd.DataFrame(
        [
            {"query_id": "q1", "retriever_name": "dense", "ndcg_at_10": 1.0},
            {"query_id": "q2", "retriever_name": "dense", "ndcg_at_10": 0.5},
            {"query_id": "q3", "retriever_name": "dense", "ndcg_at_10": 0.25},
            {"query_id": "q4", "retriever_name": "dense", "ndcg_at_10": 0.75},
            {"query_id": "q1", "retriever_name": "bm25", "ndcg_at_10": 0.8},
            {"query_id": "q2", "retriever_name": "bm25", "ndcg_at_10": 0.4},
            {"query_id": "q3", "retriever_name": "bm25", "ndcg_at_10": 0.0},
            {"query_id": "q4", "retriever_name": "bm25", "ndcg_at_10": 0.2},
        ]
    )
    per_query_df.to_csv(tables_dir / "toy_per_query.csv", index=False)
    return data_dir, tables_dir


def test_analyze_dataset_slices_writes_expected_table(tmp_path: Path) -> None:
    data_dir, tables_dir = build_toy_slice_fixture(tmp_path)
    out_path = analyze_dataset_slices("toy", tables_dir, data_dir=data_dir)
    slice_df = pd.read_csv(out_path)

    assert set(slice_df["slice_group"]) == {
        "query_length",
        "lexical_overlap",
        "num_relevant_docs",
        "question_type",
    }
    assert slice_df["small_slice"].all()

    dense_bridge = slice_df[
        (slice_df["slice_group"] == "question_type")
        & (slice_df["slice_label"] == "bridge")
        & (slice_df["retriever_name"] == "dense")
    ]
    assert dense_bridge["num_queries"].iloc[0] == 2
    assert dense_bridge["ndcg_at_10"].iloc[0] == pytest.approx(0.75)

    bm25_multi_rel = slice_df[
        (slice_df["slice_group"] == "num_relevant_docs")
        & (slice_df["slice_label"] == "more_than_one")
        & (slice_df["retriever_name"] == "bm25")
    ]
    assert bm25_multi_rel["num_queries"].iloc[0] == 1
    assert bm25_multi_rel["ndcg_at_10"].iloc[0] == pytest.approx(0.4)


def test_dataset_stats_and_lexical_slice_comparisons(tmp_path: Path) -> None:
    data_dir, tables_dir = build_toy_slice_fixture(tmp_path)
    corpus, queries, qrels = load_beir_dataset("toy", split="test", data_dir=data_dir)
    stats = compute_dataset_query_stats("toy", corpus, queries, qrels)
    assert stats["median_query_tokens"] == pytest.approx(3.5)

    per_query_df = pd.read_csv(tables_dir / "toy_per_query.csv", dtype={"query_id": str})
    slices = build_dataset_slices(corpus, queries, qrels)
    rows = compute_lexical_slice_comparisons("toy", per_query_df, slices, bootstrap_samples=100)
    assert len(rows) == 3
    assert {row["slice_label"] for row in rows} == {"low", "medium", "high"}

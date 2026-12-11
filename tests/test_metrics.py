import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import (
    all_gold_recall_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)


def test_perfect_ranking() -> None:
    ranked = ["d1", "d2", "d3"]
    qrel = {"d1": 1, "d2": 1}

    assert recall_at_k(ranked, qrel, k=3) == pytest.approx(1.0)
    assert reciprocal_rank_at_k(ranked, qrel, k=3) == pytest.approx(1.0)
    assert ndcg_at_k(ranked, qrel, k=3) == pytest.approx(1.0)


def test_no_relevant_doc_in_list() -> None:
    ranked = ["d1", "d2", "d3"]
    qrel = {"d9": 1, "d10": 2}

    assert recall_at_k(ranked, qrel, k=3) == pytest.approx(0.0)
    assert reciprocal_rank_at_k(ranked, qrel, k=3) == pytest.approx(0.0)
    assert ndcg_at_k(ranked, qrel, k=3) == pytest.approx(0.0)


def test_first_hit_at_rank_three() -> None:
    ranked = ["d1", "d2", "d3", "d4"]
    relevant = {"d3", "d4"}

    assert reciprocal_rank_at_k(ranked, relevant, k=10) == pytest.approx(1.0 / 3.0)
    assert reciprocal_rank_at_k(ranked, relevant, k=2) == pytest.approx(0.0)


def test_ndcg_two_relevant_at_ranks_one_and_four() -> None:
    ranked = ["d1", "d2", "d3", "d4"]
    qrel = {"d1": 1, "d4": 1}

    expected_dcg = 1.0 / math.log2(2) + 1.0 / math.log2(5)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    expected_ndcg = expected_dcg / expected_idcg

    assert ndcg_at_k(ranked, qrel, k=4) == pytest.approx(expected_ndcg)
    assert ndcg_at_k(ranked, qrel, k=10) == pytest.approx(expected_ndcg)


def test_recall_relevant_doc_just_outside_k() -> None:
    ranked = ["d1", "d2", "d3", "d4"]
    single_relevant = {"d4"}
    two_relevant = {"d2", "d4"}

    assert recall_at_k(ranked, single_relevant, k=3) == pytest.approx(0.0)
    assert recall_at_k(ranked, single_relevant, k=4) == pytest.approx(1.0)
    assert recall_at_k(ranked, two_relevant, k=3) == pytest.approx(0.5)


def test_ndcg_graded_relevance() -> None:
    ranked = ["d1", "d2", "d3"]
    qrel = {"d1": 1, "d2": 2}

    expected_dcg = 1.0 / math.log2(2) + 2.0 / math.log2(3)
    expected_idcg = 2.0 / math.log2(2) + 1.0 / math.log2(3)
    expected_ndcg = expected_dcg / expected_idcg

    assert ndcg_at_k(ranked, qrel, k=3) == pytest.approx(expected_ndcg)


def test_ndcg_ideal_truncates_at_k() -> None:
    ranked = ["d1", "d2", "d3"]
    qrel = {"d1": 2, "d2": 1, "d4": 3}

    expected_dcg = 2.0 / math.log2(2) + 1.0 / math.log2(3)
    expected_idcg = 3.0 / math.log2(2) + 2.0 / math.log2(3)
    expected_ndcg = expected_dcg / expected_idcg

    assert ndcg_at_k(ranked, qrel, k=2) == pytest.approx(expected_ndcg)


def test_empty_and_zero_cutoff_cases() -> None:
    assert recall_at_k([], {"d1"}, k=10) == pytest.approx(0.0)
    assert reciprocal_rank_at_k(["d1"], set(), k=10) == pytest.approx(0.0)
    assert ndcg_at_k(["d1"], {"d1": 1}, k=0) == pytest.approx(0.0)
    assert all_gold_recall_at_k(["d1"], {"d1"}, k=0) == pytest.approx(0.0)
    assert all_gold_recall_at_k(["d1"], set(), k=10) == pytest.approx(0.0)


def test_all_gold_recall_at_k_requires_every_relevant_doc() -> None:
    ranked = ["d1", "d2", "d3", "d4"]
    gold = {"d1", "d3"}

    assert all_gold_recall_at_k(ranked, gold, k=2) == pytest.approx(0.0)
    assert recall_at_k(ranked, gold, k=2) == pytest.approx(0.5)
    assert all_gold_recall_at_k(ranked, gold, k=3) == pytest.approx(1.0)
    assert all_gold_recall_at_k(ranked, {"d1": 1, "d4": 1}, k=3) == pytest.approx(0.0)
    assert all_gold_recall_at_k(ranked, {"d1": 1, "d4": 1}, k=4) == pytest.approx(1.0)

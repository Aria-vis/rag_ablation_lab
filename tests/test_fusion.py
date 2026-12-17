import pytest

from src.fusion import max_score_fusion, reciprocal_rank_fusion


def test_rrf_two_lists_with_overlap_and_tie() -> None:
    list_a = ["d1", "d2", "d3"]
    list_b = ["d2", "d1", "d4"]

    fused = reciprocal_rank_fusion([list_a, list_b], rrf_k=60)
    fused_swapped = reciprocal_rank_fusion([list_b, list_a], rrf_k=60)

    expected_top_score = 1.0 / 61.0 + 1.0 / 62.0
    expected_tail_score = 1.0 / 63.0

    assert [doc_id for doc_id, score in fused] == ["d1", "d2", "d3", "d4"]
    assert fused == fused_swapped
    assert fused[0][1] == pytest.approx(expected_top_score)
    assert fused[1][1] == pytest.approx(expected_top_score)
    assert fused[2][1] == pytest.approx(expected_tail_score)
    assert fused[3][1] == pytest.approx(expected_tail_score)


def test_rrf_overlap_beats_single_top_hit() -> None:
    list_a = ["d1", "d2"]
    list_b = ["d3", "d2"]

    fused = reciprocal_rank_fusion([list_a, list_b], rrf_k=60)

    assert [doc_id for doc_id, score in fused] == ["d2", "d1", "d3"]
    assert fused[0][1] == pytest.approx(2.0 / 62.0)
    assert fused[1][1] == pytest.approx(1.0 / 61.0)
    assert fused[2][1] == pytest.approx(1.0 / 61.0)


def test_rrf_accepts_scored_tuples_and_deduplicates_within_list() -> None:
    list_a = [("d1", 0.9), ("d1", 0.8), ("d2", 0.7)]
    list_b = [("d2", 12.0)]

    fused = reciprocal_rank_fusion([list_a, list_b], rrf_k=60)
    scores_by_id = dict(fused)

    assert scores_by_id["d1"] == pytest.approx(1.0 / 61.0)
    assert scores_by_id["d2"] == pytest.approx(1.0 / 63.0 + 1.0 / 61.0)


def test_max_score_fusion_keeps_highest_score_and_breaks_ties() -> None:
    list_a = [("d1", 0.8), ("d2", 0.5)]
    list_b = [("d2", 0.9), ("d3", 0.8)]

    fused = max_score_fusion([list_a, list_b])

    assert [doc_id for doc_id, score in fused] == ["d2", "d1", "d3"]
    assert fused[0][1] == pytest.approx(0.9)
    assert fused[1][1] == pytest.approx(0.8)
    assert fused[2][1] == pytest.approx(0.8)


def test_fusion_empty_inputs() -> None:
    assert reciprocal_rank_fusion([], rrf_k=60) == []
    assert reciprocal_rank_fusion([[], []], rrf_k=60) == []
    assert max_score_fusion([[], []]) == []


def test_weighted_rrf_prioritizes_higher_weight_list_and_validates_length() -> None:
    fused = reciprocal_rank_fusion([["d1"], ["d2"]], rrf_k=60, weights=[3.0, 1.0])
    assert [doc_id for doc_id, score in fused] == ["d1", "d2"]
    assert fused[0][1] == pytest.approx(3.0 / 61.0)
    assert fused[1][1] == pytest.approx(1.0 / 61.0)

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["d1"], ["d2"]], rrf_k=60, weights=[1.0])

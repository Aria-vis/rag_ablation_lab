import pytest

from src.significance import paired_bootstrap_ci


def test_paired_bootstrap_detects_clear_positive_gain() -> None:
    baseline = [0.2, 0.3, 0.4, 0.5, 0.3, 0.2, 0.4, 0.3]
    candidate = [0.4, 0.5, 0.6, 0.7, 0.5, 0.4, 0.6, 0.5]

    ci_stats = paired_bootstrap_ci(candidate, baseline, bootstrap_samples=500, random_seed=42)

    assert ci_stats["mean_diff"] == pytest.approx(0.2)
    assert ci_stats["ci_low"] == pytest.approx(0.2)
    assert ci_stats["ci_high"] == pytest.approx(0.2)
    assert ci_stats["interval_excludes_zero"] is True


def test_paired_bootstrap_detects_clear_negative_drop() -> None:
    baseline = [0.6, 0.7, 0.8, 0.7, 0.6, 0.8]
    candidate = [0.4, 0.5, 0.5, 0.4, 0.4, 0.5]

    ci_stats = paired_bootstrap_ci(candidate, baseline, bootstrap_samples=500, random_seed=42)

    assert ci_stats["mean_diff"] < 0.0
    assert ci_stats["ci_high"] < 0.0
    assert ci_stats["interval_excludes_zero"] is True


def test_paired_bootstrap_noisy_zero_mean_includes_zero() -> None:
    baseline = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    candidate = [0.8, 0.2, 0.8, 0.2, 0.8, 0.2, 0.8, 0.2]

    ci_stats = paired_bootstrap_ci(candidate, baseline, bootstrap_samples=1000, random_seed=42)

    assert ci_stats["mean_diff"] == pytest.approx(0.0)
    assert ci_stats["ci_low"] < 0.0
    assert ci_stats["ci_high"] > 0.0
    assert ci_stats["interval_excludes_zero"] is False


def test_paired_bootstrap_identical_scores_and_seed_reproducibility() -> None:
    scores = [0.1, 0.4, 0.7, 0.9, 0.2]
    same = paired_bootstrap_ci(scores, scores, bootstrap_samples=200, random_seed=42)
    assert same["mean_diff"] == pytest.approx(0.0)
    assert same["ci_low"] == pytest.approx(0.0)
    assert same["ci_high"] == pytest.approx(0.0)
    assert same["interval_excludes_zero"] is False

    cand = [0.2, 0.6, 0.5, 0.8, 0.4]
    run_one = paired_bootstrap_ci(cand, scores, bootstrap_samples=400, random_seed=7)
    run_two = paired_bootstrap_ci(cand, scores, bootstrap_samples=400, random_seed=7)
    assert run_one == run_two


def test_paired_bootstrap_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_ci([0.1, 0.2], [0.1])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([], [])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([0.1], [0.2], bootstrap_samples=0)


def test_paired_bootstrap_confidence_level_widens_interval() -> None:
    baseline = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    candidate = [0.7, 0.3, 0.8, 0.4, 0.7, 0.4, 0.6, 0.5]
    ci_95 = paired_bootstrap_ci(
        candidate, baseline, bootstrap_samples=500, random_seed=42, confidence_level=0.95
    )
    ci_995 = paired_bootstrap_ci(
        candidate, baseline, bootstrap_samples=500, random_seed=42, confidence_level=0.995
    )
    assert ci_995["ci_low"] <= ci_95["ci_low"]
    assert ci_995["ci_high"] >= ci_95["ci_high"]

import numpy as np


def paired_bootstrap_ci(
    candidate_scores: list[float] | np.ndarray,
    baseline_scores: list[float] | np.ndarray,
    bootstrap_samples: int = 1000,
    random_seed: int = 42,
    confidence_level: float = 0.95,
) -> dict[str, float | bool]:
    """Compute mean difference and percentile confidence interval via paired bootstrap."""
    candidate = np.asarray(candidate_scores, dtype="float64")
    baseline = np.asarray(baseline_scores, dtype="float64")
    if candidate.shape != baseline.shape or candidate.ndim != 1:
        raise ValueError("candidate_scores and baseline_scores must be equal-length 1D sequences.")
    if len(candidate) == 0:
        raise ValueError("Cannot bootstrap empty score sequences.")
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive.")

    diffs = candidate - baseline
    mean_diff = float(np.mean(diffs))
    rng = np.random.default_rng(random_seed)
    indices = rng.integers(0, len(diffs), size=(bootstrap_samples, len(diffs)))
    sampled_means = diffs[indices].mean(axis=1)

    alpha = (1.0 - confidence_level) * 50.0
    ci_low = float(np.percentile(sampled_means, alpha))
    ci_high = float(np.percentile(sampled_means, 100.0 - alpha))
    excludes_zero = bool(ci_low > 0.0 or ci_high < 0.0)

    return {
        "baseline_mean": float(np.mean(baseline)),
        "candidate_mean": float(np.mean(candidate)),
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "interval_excludes_zero": excludes_zero,
    }

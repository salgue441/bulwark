import math

import numpy as np
import pytest

from bulwark.metrics import (
    MetricSummary,
    auroc,
    bootstrap_ci,
    clean_cost,
    mean_std,
    summarize,
    tpr_at_fpr,
)


def noisy_scores(n_real: int, n_fake: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    scores = np.concatenate([rng.normal(0.0, 1.0, n_real), rng.normal(1.0, 1.0, n_fake)])
    labels = np.concatenate([np.zeros(n_real, int), np.ones(n_fake, int)])
    return scores, labels


# --- auroc ------------------------------------------------------------------------------------


def test_auroc_matches_hand_computed_value() -> None:
    # Pairs (fake, real) ranked correctly: (0.35 > 0.1), (0.8 > 0.1), (0.8 > 0.4) -> 3 of 4.
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    labels = np.array([0, 0, 1, 1])
    assert auroc(scores, labels) == pytest.approx(0.75)


def test_auroc_is_one_for_perfect_separation() -> None:
    assert auroc(np.array([0.0, 0.1, 0.9, 1.0]), np.array([0, 0, 1, 1])) == pytest.approx(1.0)


def test_auroc_is_zero_for_inverted_ranking() -> None:
    assert auroc(np.array([0.9, 1.0, 0.0, 0.1]), np.array([0, 0, 1, 1])) == pytest.approx(0.0)


def test_auroc_counts_ties_as_half() -> None:
    assert auroc(np.array([0.5, 0.5]), np.array([0, 1])) == pytest.approx(0.5)


@pytest.mark.parametrize("label", [0, 1])
def test_auroc_rejects_single_class(label: int) -> None:
    with pytest.raises(ValueError):
        auroc(np.array([0.1, 0.2, 0.3]), np.full(3, label))


# --- tpr_at_fpr -------------------------------------------------------------------------------

# Reals score 0.1, 0.2, 0.3, 0.5; fakes 0.9, 0.5, 0.5, 0.4. The ROC operating points are
# (FPR, TPR) = (0, 0), (0, 0.25) at 0.9, (0.25, 0.75) at 0.5 (a tie: one real and two fakes),
# (0.25, 1.0) at 0.4, then FPR rises. Linear interpolation at FPR 0.2 would claim 0.65.
TIE_SCORES = np.array([0.1, 0.2, 0.3, 0.5, 0.9, 0.5, 0.5, 0.4])
TIE_LABELS = np.array([0, 0, 0, 0, 1, 1, 1, 1])


def test_tpr_at_fpr_does_not_interpolate_between_operating_points() -> None:
    assert tpr_at_fpr(TIE_SCORES, TIE_LABELS, 0.2) == pytest.approx(0.25)


def test_tpr_at_fpr_takes_best_point_at_exact_target() -> None:
    assert tpr_at_fpr(TIE_SCORES, TIE_LABELS, 0.25) == pytest.approx(1.0)


def test_tpr_at_fpr_with_zero_target_uses_points_without_false_positives() -> None:
    assert tpr_at_fpr(TIE_SCORES, TIE_LABELS, 0.0) == pytest.approx(0.25)


def test_tpr_at_fpr_at_one_percent_on_large_sample() -> None:
    # 200 reals score 0..199; 100 fakes score 197.5 and above except 50 that score -1.
    # FPR <= 1% allows at most 2 reals above threshold: threshold 197.5 keeps 50 fakes, 2 reals.
    reals = np.arange(200, dtype=float)
    fakes = np.concatenate([np.linspace(197.5, 300.0, 50), np.full(50, -1.0)])
    scores = np.concatenate([reals, fakes])
    labels = np.concatenate([np.zeros(200, int), np.ones(100, int)])
    assert tpr_at_fpr(scores, labels, 0.01) == pytest.approx(0.5)


def test_tpr_at_fpr_is_one_for_perfect_separation() -> None:
    scores = np.array([0.0, 0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 0, 1, 1])
    assert tpr_at_fpr(scores, labels, 0.01) == pytest.approx(1.0)


# --- bootstrap_ci -----------------------------------------------------------------------------


def test_bootstrap_ci_contains_point_estimate() -> None:
    scores, labels = noisy_scores(60, 40)
    low, high = bootstrap_ci(scores, labels, auroc, n=200, seed=0)
    assert low <= auroc(scores, labels) <= high


def test_bootstrap_ci_has_positive_width_on_noisy_data() -> None:
    scores, labels = noisy_scores(60, 40)
    low, high = bootstrap_ci(scores, labels, auroc, n=200, seed=0)
    assert low < high


def test_bootstrap_ci_is_deterministic_in_seed() -> None:
    scores, labels = noisy_scores(60, 40)
    first = bootstrap_ci(scores, labels, auroc, n=100, seed=3)
    second = bootstrap_ci(scores, labels, auroc, n=100, seed=3)
    assert first == second


def test_bootstrap_ci_depends_on_seed() -> None:
    scores, labels = noisy_scores(60, 40)
    first = bootstrap_ci(scores, labels, auroc, n=100, seed=3)
    second = bootstrap_ci(scores, labels, auroc, n=100, seed=4)
    assert first != second


def test_bootstrap_ci_keeps_both_classes_in_every_replicate() -> None:
    # With a single generated image an unstratified resample would often drop it and make
    # auroc raise; stratified resampling never does.
    scores, labels = noisy_scores(30, 1)
    low, high = bootstrap_ci(scores, labels, auroc, n=200, seed=0)
    assert 0.0 <= low <= high <= 1.0


def test_bootstrap_ci_narrows_with_larger_alpha() -> None:
    scores, labels = noisy_scores(60, 40)
    wide = bootstrap_ci(scores, labels, auroc, n=300, seed=0, alpha=0.05)
    narrow = bootstrap_ci(scores, labels, auroc, n=300, seed=0, alpha=0.5)
    assert wide[0] <= narrow[0] <= narrow[1] <= wide[1]
    assert narrow[1] - narrow[0] < wide[1] - wide[0]


def test_bootstrap_ci_accepts_any_metric() -> None:
    scores, labels = noisy_scores(60, 40)

    def tpr_at_5(s: np.ndarray, y: np.ndarray) -> float:
        return tpr_at_fpr(s, y, 0.05)

    low, high = bootstrap_ci(scores, labels, tpr_at_5, n=100, seed=0)
    assert 0.0 <= low <= tpr_at_5(scores, labels) <= high <= 1.0


# --- summarize and MetricSummary --------------------------------------------------------------


def test_summarize_without_bootstrap_collapses_interval_to_point() -> None:
    scores, labels = noisy_scores(30, 20)
    summary = summarize(scores, labels, target_fpr=0.05, bootstrap=0, seed=0)
    assert summary.auroc == pytest.approx(auroc(scores, labels))
    assert summary.auroc_low == summary.auroc
    assert summary.auroc_high == summary.auroc


def test_summarize_reports_tpr_target_and_class_counts() -> None:
    scores, labels = noisy_scores(30, 20)
    summary = summarize(scores, labels, target_fpr=0.05, bootstrap=0, seed=0)
    assert summary.tpr_at_fpr == pytest.approx(tpr_at_fpr(scores, labels, 0.05))
    assert summary.target_fpr == 0.05
    assert summary.n_real == 30
    assert summary.n_fake == 20


def test_summarize_with_bootstrap_brackets_point_estimate() -> None:
    scores, labels = noisy_scores(30, 20)
    summary = summarize(scores, labels, target_fpr=0.01, bootstrap=100, seed=0)
    assert summary.auroc_low <= summary.auroc <= summary.auroc_high
    assert summary.auroc_low < summary.auroc_high


def test_summarize_returns_metric_summary() -> None:
    scores, labels = noisy_scores(10, 10)
    assert isinstance(
        summarize(scores, labels, target_fpr=0.01, bootstrap=0, seed=0), MetricSummary
    )


def test_metric_summary_as_dict_flattens_to_floats() -> None:
    scores, labels = noisy_scores(30, 20)
    flat = summarize(scores, labels, target_fpr=0.05, bootstrap=0, seed=0).as_dict()
    expected_keys = {
        "auroc",
        "auroc_low",
        "auroc_high",
        "tpr_at_fpr",
        "target_fpr",
        "accuracy",
        "n_real",
        "n_fake",
    }
    assert set(flat) == expected_keys
    assert all(isinstance(value, float) for value in flat.values())
    assert flat["n_real"] == 30.0
    assert flat["n_fake"] == 20.0


def test_summarize_accuracy_predicts_generated_only_for_logit_strictly_above_zero() -> None:
    # Real: -1.0 right, 0.0 right (a zero logit is not "generated"), 0.5 wrong.
    # Generated: 2.0 right, 0.0 wrong, -0.3 wrong, 0.1 right.  4 of 7 correct.
    scores = np.array([-1.0, 0.0, 0.5, 2.0, 0.0, -0.3, 0.1])
    labels = np.array([0, 0, 0, 1, 1, 1, 1])

    summary = summarize(scores, labels, target_fpr=0.05, bootstrap=0, seed=0)

    assert summary.accuracy == pytest.approx(4 / 7)


def test_summarize_accuracy_is_one_when_the_sign_separates_the_classes() -> None:
    scores = np.array([-3.0, -0.01, 0.01, 4.0])
    labels = np.array([0, 0, 1, 1])
    assert summarize(scores, labels, target_fpr=0.05, bootstrap=0, seed=0).accuracy == 1.0


def test_summarize_accuracy_ignores_ranking_and_uses_the_fixed_threshold() -> None:
    # Perfectly ranked (AUROC 1) but every logit is positive: only the generated ones count.
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    labels = np.array([0, 0, 1, 1])
    summary = summarize(scores, labels, target_fpr=0.05, bootstrap=0, seed=0)
    assert summary.auroc == 1.0
    assert summary.accuracy == pytest.approx(0.5)


def test_metric_summary_as_dict_carries_accuracy() -> None:
    scores = np.array([-1.0, 0.0, 0.5, 2.0, 0.0, -0.3, 0.1])
    labels = np.array([0, 0, 0, 1, 1, 1, 1])
    flat = summarize(scores, labels, target_fpr=0.05, bootstrap=0, seed=0).as_dict()
    assert flat["accuracy"] == pytest.approx(4 / 7)


# --- mean_std and clean_cost ------------------------------------------------------------------


def test_mean_std_uses_sample_standard_deviation() -> None:
    mean, std = mean_std([1.0, 2.0, 3.0, 4.0])
    assert mean == pytest.approx(2.5)
    assert std == pytest.approx(math.sqrt(5 / 3))


def test_mean_std_of_single_value_has_zero_std() -> None:
    assert mean_std([0.7]) == (pytest.approx(0.7), 0.0)


def test_mean_std_of_constant_values_has_zero_std() -> None:
    assert mean_std([0.3, 0.3, 0.3])[1] == pytest.approx(0.0)


def test_clean_cost_is_positive_when_defense_loses_accuracy() -> None:
    assert clean_cost(0.9, 0.85) == pytest.approx(0.05)


def test_clean_cost_is_negative_when_defense_gains_accuracy() -> None:
    assert clean_cost(0.8, 0.9) == pytest.approx(-0.1)

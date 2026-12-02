"""Testes das estatísticas de comparação e diagnóstico. Todos usam números inventados."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from credit_risk.evaluation import (
    bonferroni_alpha,
    compare_paired,
    corrected_ttest,
    friedman_p,
    ks_statistic,
    repeated_splits,
    risk_groups,
    score_diagnostics,
    size_ratio,
    univariate_auc,
)


def test_corrected_ttest_follows_the_nadeau_bengio_formula():
    differences = np.array([0.02, 0.01, 0.03, -0.01, 0.02, 0.015])
    t, p = corrected_ttest(differences, ratio=0.25)

    k = differences.size
    expected_t = differences.mean() / np.sqrt((1 / k + 0.25) * differences.var(ddof=1))
    assert t == pytest.approx(expected_t)
    assert p == pytest.approx(2 * stats.t.sf(abs(expected_t), df=k - 1))


def test_correction_makes_the_test_more_conservative_than_the_plain_t_test():
    differences = np.array([0.02, 0.01, 0.03, -0.01, 0.02, 0.015])
    _, corrected = corrected_ttest(differences, ratio=0.25)
    _, plain = corrected_ttest(differences, ratio=0.0)  # ratio 0 = teste t pareado comum
    assert plain == pytest.approx(stats.ttest_1samp(differences, 0).pvalue)
    assert corrected > plain


def test_corrected_ttest_handles_constant_differences():
    assert corrected_ttest([0.0, 0.0, 0.0], ratio=0.25) == (0.0, 1.0)
    t, p = corrected_ttest([0.01, 0.01], ratio=0.25)
    assert t == np.inf and p == 0.0


@pytest.mark.parametrize("differences", [[0.1], [[0.1, 0.2]]])
def test_corrected_ttest_rejects_too_few_or_badly_shaped_differences(differences):
    with pytest.raises(ValueError):
        corrected_ttest(differences, ratio=0.25)


def test_compare_paired_reports_mean_difference_wins_and_corrected_interval():
    result = compare_paired([0.8, 0.7, 0.9, 0.6], [0.7, 0.75, 0.8, 0.5], ratio=0.25)
    assert result["diferenca_media"] == pytest.approx(0.0625)
    assert result["vitorias"] == 3
    assert result["folds"] == 4
    differences = [0.1, -0.05, 0.1, 0.1]
    standard_error = np.sqrt(0.5 * np.var(differences, ddof=1))
    expected = stats.t.interval(0.95, df=3, loc=0.0625, scale=standard_error)
    assert (result["ic95_inferior"], result["ic95_superior"]) == pytest.approx(expected)


def test_compare_paired_requires_the_same_folds():
    with pytest.raises(ValueError, match="mesmos folds"):
        compare_paired([0.8, 0.7], [0.7], ratio=0.25)


def test_repeated_splits_validate_each_client_once_per_repetition():
    target = pd.Series([0] * 30 + [1] * 20)
    folds = repeated_splits(target, n_splits=5, n_repeats=3)
    assert len(folds) == 15
    counts = np.bincount(np.concatenate([validation for _, validation in folds]), minlength=50)
    assert (counts == 3).all()
    assert size_ratio(folds) == pytest.approx(0.25)


def test_repeated_splits_are_reproducible():
    target = pd.Series([0] * 30 + [1] * 20)
    first = repeated_splits(target, n_repeats=2)
    second = repeated_splits(target, n_repeats=2)
    for (train_a, val_a), (train_b, val_b) in zip(first, second, strict=True):
        assert np.array_equal(train_a, train_b) and np.array_equal(val_a, val_b)


def test_friedman_detects_a_model_that_always_ranks_first():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.6, 0.7, size=20)
    p = friedman_p(base + 0.05, base, base - 0.05)
    assert p < 0.001
    with pytest.raises(ValueError):
        friedman_p(base, base)


def test_bonferroni_divides_alpha_by_the_number_of_comparisons():
    assert bonferroni_alpha(3) == pytest.approx(0.05 / 3)
    with pytest.raises(ValueError):
        bonferroni_alpha(0)


@pytest.mark.parametrize("direction", [1, -1])
def test_ks_matches_the_two_sample_statistic(direction):
    rng = np.random.default_rng(1)
    target = np.array([1] * 80 + [0] * 120)
    scores = direction * np.concatenate([rng.normal(1, 1, 80), rng.normal(0, 1, 120)])
    expected = stats.ks_2samp(scores[target == 1], scores[target == 0]).statistic
    assert ks_statistic(target, scores) == pytest.approx(expected)


def test_score_diagnostics_of_a_perfect_score():
    target = [0, 0, 0, 1]
    result = score_diagnostics(target, [0.0, 0.1, 0.2, 0.9])
    assert result["auc"] == 1.0 and result["gini"] == 1.0 and result["ks"] == 1.0
    assert result["brier_referencia"] == pytest.approx(0.25 * 0.75)
    assert result["brier"] == pytest.approx((0.01 + 0.04 + 0.01) / 4)


def test_risk_groups_have_equal_sizes_and_group_one_is_the_lowest_risk():
    probabilities = np.linspace(0.05, 0.95, 20)
    target = (probabilities > 0.5).astype(int)
    table = risk_groups(target, probabilities, n_groups=4)
    assert table["clientes"].tolist() == [5, 5, 5, 5]
    assert table["inadimplentes"].sum() == target.sum()
    assert table["taxa_prevista"].is_monotonic_increasing
    assert table.loc[1, "taxa_observada"] == 0.0 and table.loc[4, "taxa_observada"] == 1.0


def test_risk_groups_break_ties_to_keep_equal_sizes():
    table = risk_groups([0, 1] * 10, [0.3] * 20, n_groups=5)
    assert table["clientes"].tolist() == [4, 4, 4, 4, 4]


def test_univariate_auc_ignores_missing_values():
    target = pd.Series([0, 0, 1, 1, 1])
    values = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan])
    auc, used = univariate_auc(target, values)
    assert auc == 1.0 and used == 4

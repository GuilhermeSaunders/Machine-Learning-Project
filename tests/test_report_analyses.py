"""Testes das análises do relatório final. Todos usam dados inventados."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.application import (
    APPLICATION_CATEGORICAL_FEATURES,
    APPLICATION_FEATURES,
    APPLICATION_NUMERIC_FEATURES,
)
from credit_risk.behavioral import ORDER_FEATURES
from credit_risk.evaluation import repeated_splits
from credit_risk.report_analyses import (
    age_group,
    compare_algorithms,
    comparisons_table,
    duplicate_counts,
    extra_application_features,
    forest_permutation_importance,
    history_versus_application,
    iqr_outlier_share,
    logistic_coefficients,
    nested_search,
    open_ended_labels,
    order_by_id,
    pairwise_tests,
    partner_age_cell,
    policy_example,
    recurrent_positions,
    strong_pairs,
    top_group_range,
)

APP_NUMERIC = list(APPLICATION_NUMERIC_FEATURES)
APP_CATEGORICAL = list(APPLICATION_CATEGORICAL_FEATURES)


def make_application(n: int = 240, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Base inventada com as dez variáveis de aplicação. A idade do CNPJ explica o alvo."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "idade_cnpj": rng.choice([300.0, 1450.0, 4500.0, 16500.0], size=n),
            "segmento_cliente": rng.choice(["a", "b", "c"], size=n),
            "fonte_cliente": rng.choice(["x", "y"], size=n),
            "natureza_juridica": rng.choice(["p", "q"], size=n),
            "serasa_tem_negativacao": rng.integers(0, 2, size=n).astype(float),
            "serasa_contagem_negativacoes": rng.integers(0, 4, size=n).astype(float),
            "serasa_socio_tem_negativacao": rng.integers(0, 2, size=n).astype(float),
            "esta_no_ifood": rng.integers(0, 2, size=n).astype(float),
            "esta_no_google_maps": rng.integers(0, 2, size=n).astype(float),
            "google_maps_avaliacoes_faixa": rng.choice(["Ausente", "0", "1–9"], size=n),
        }
    )
    noise = rng.normal(scale=0.6, size=n)
    target = (np.log(frame["idade_cnpj"]) / 10 + noise < 0.6).astype("int8")
    return frame[list(APPLICATION_FEATURES)], pd.Series(target, name="inadimplente")


def make_behavioral(app_X: pd.DataFrame, app_y: pd.Series, recurrent: np.ndarray, seed: int = 1):
    """Recorrentes inventados: as variáveis de aplicação deles mais oito agregados."""
    rng = np.random.default_rng(seed)
    beh_X = app_X.iloc[recurrent].reset_index(drop=True)
    beh_y = app_y.iloc[recurrent].reset_index(drop=True)
    for column in ORDER_FEATURES:
        beh_X[column] = rng.normal(size=len(beh_X)) + beh_y.to_numpy() * 0.5
    return beh_X, beh_y


def test_age_group_puts_each_band_midpoint_in_one_group():
    midpoints = pd.Series([300.0, 400.0, 1450.0, 1800.0, 4500.0, 6500.0, 16500.0])
    assert age_group(midpoints).tolist() == [
        "<1 ano",
        "1–4,4 anos",
        "1–4,4 anos",
        "4,4–13,7 anos",
        "4,4–13,7 anos",
        ">13,7 anos",
        ">13,7 anos",
    ]


def test_partner_age_cell_combines_partner_and_age():
    frame = pd.DataFrame(
        {"serasa_socio_tem_negativacao": [0.0, 1.0], "idade_cnpj": [300.0, 16500.0]}
    )
    assert partner_age_cell(frame).tolist() == [
        "sem sócio neg. | <1 ano",
        "sócio neg. | >13,7 anos",
    ]


def test_order_by_id_and_recurrent_positions_follow_the_textual_id():
    customers = pd.DataFrame({"id_cliente": [" 3", "10", "1", "2"], "x": [0, 1, 2, 3]})
    ordered = order_by_id(customers)
    assert ordered["id_cliente"].str.strip().tolist() == ["1", "10", "2", "3"]

    orders = pd.DataFrame({"id_cliente": [3, 3, 10, 2, 2, 2]})
    positions = recurrent_positions(ordered, orders)
    # Recorrentes (2+ pedidos): "2" e "3", nas posições 2 e 3 da base ordenada.
    assert positions.tolist() == [2, 3]


def test_extra_application_features_converts_bands_creditors_and_protests():
    customers = pd.DataFrame(
        {
            "capital_social": ["(0, 10]", "(10, 30]", pd.NA],
            "serasa_credores": ["A, A, B", pd.NA, ""],
            "serasa_contagem_negativacoes": ["0", "1", "2"],
            "serasa_contagem_protestos": ["2", "0", "1"],
            "serasa_socio_tem_negativacao": ["0", "1", "0"],
        },
        dtype="string",
    )
    extra = extra_application_features(customers)
    assert extra["capital_social"].tolist()[:2] == [5.0, 20.0]
    assert np.isnan(extra["capital_social"].iloc[2])
    assert extra["serasa_credores_observados"].tolist()[:2] == [3.0, 0.0]
    assert extra["serasa_segmentos_distintos"].tolist()[:2] == [2.0, 0.0]
    assert np.isnan(extra["serasa_credores_observados"].iloc[2])  # lista inválida vira nulo
    assert extra["serasa_contagem_protestos"].tolist() == [2.0, 0.0, 1.0]


def test_duplicate_counts_ignore_identifiers():
    table = pd.DataFrame({"id": [1, 2, 3, 4, 5], "a": [1, 1, 1, 2, 3], "b": [0, 0, 0, 1, 1]})
    assert duplicate_counts(table, ["id"]) == {"linhas_envolvidas": 3, "copias_extras": 2}


def test_open_ended_labels_and_iqr_share():
    assert open_ended_labels(pd.Series(["(0, 5]", "(5, inf]", None])) == ["(5, inf]"]
    assert open_ended_labels(pd.Series(["(0, 5]", "(5, 10]"])) == []
    values = pd.Series([1.0, 2.0, 2.0, 3.0, 100.0])
    assert iqr_outlier_share(values) == pytest.approx(0.2)


def test_strong_pairs_lists_each_pair_once_by_strength():
    matrix = pd.DataFrame(
        [[1.0, 0.9, -0.5], [0.9, 1.0, 0.1], [-0.5, 0.1, 1.0]],
        index=["a", "b", "c"],
        columns=["a", "b", "c"],
    )
    pairs = strong_pairs(matrix)
    assert pairs[["a", "b"]].values.tolist() == [["a", "b"], ["a", "c"]]


def test_policy_example_reads_the_highest_risk_group():
    groups = pd.DataFrame(
        {"clientes": [10, 10, 10], "inadimplentes": [1, 3, 6]}, index=pd.Index([1, 2, 3])
    )
    result = policy_example(groups)
    assert result["inadimplentes_no_grupo_de_maior_risco"] == 6
    assert result["parcela_dos_inadimplentes_no_grupo_de_maior_risco"] == pytest.approx(0.6)
    assert result["parcela_dos_inadimplentes_nos_dois_grupos_de_maior_risco"] == pytest.approx(0.9)
    assert result["taxa_dos_demais_grupos"] == pytest.approx(0.2)
    assert result["bons_clientes_no_grupo_de_maior_risco"] == 4


def test_top_group_range_only_varies_when_there_are_ties():
    target = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    distinct = np.linspace(0.1, 1.0, 10)
    low, high = top_group_range(target, distinct, n_groups=2)
    assert low == high == int(target[5:].sum())
    tied = np.array([0.1] * 4 + [0.5] * 6)  # o grupo de cima (5) sai do bloco empatado de 6
    low, high = top_group_range(target, tied, n_groups=2)
    assert low < high


def test_top_group_range_matches_the_upper_quantile_when_groups_have_unequal_sizes():
    target = [0, 0, 0, 0, 0, 1, 1, 1]
    scores = np.linspace(0.1, 0.8, len(target))

    assert top_group_range(target, scores, n_groups=3) == (3, 3)


def test_nested_search_returns_one_choice_per_outer_fold():
    X, y = make_application()
    folds = repeated_splits(y, n_repeats=1)
    aucs, chosen = nested_search(
        "regressao_logistica",
        X,
        y,
        folds,
        APP_NUMERIC,
        APP_CATEGORICAL,
        grid={"model__C": [0.1, 1.0]},
        inner_splits=2,
    )
    assert len(aucs) == len(chosen) == 5
    assert all(choice in ("C=0.1", "C=1.0") for choice in chosen)
    assert aucs.mean() > 0.6


def test_compare_algorithms_and_pairwise_tests_without_search():
    X, y = make_application()
    fixed = repeated_splits(y, n_repeats=1)
    repeated = repeated_splits(y, n_repeats=2)
    table, scores = compare_algorithms(
        X, y, APP_NUMERIC, APP_CATEGORICAL, fixed, repeated, search=False
    )
    assert table["modelo"].tolist() == ["RL", "RF", "XGB"]
    assert all(len(values) == 10 for values in scores.values())
    tests, friedman = pairwise_tests(scores, ratio=0.25)
    assert tests["par"].tolist() == ["RF − RL", "XGB − RL", "XGB − RF"]
    assert 0 <= friedman <= 1


def test_compare_algorithms_with_search_records_the_choices():
    X, y = make_application()
    folds = repeated_splits(y, n_repeats=1)
    table, _ = compare_algorithms(
        X,
        y,
        APP_NUMERIC,
        APP_CATEGORICAL,
        folds,
        folds,
        models=["regressao_logistica"],
        grids={"regressao_logistica": {"model__C": [0.1, 1.0]}},
        inner_splits=2,
    )
    row = table.iloc[0]
    assert len(row["escolhas_por_fold"].split(" | ")) == 5
    assert row["escolha_base_inteira"] in ("C=0.1", "C=1.0")
    assert 0.5 < row["aninhada_media"] <= 1


def test_history_versus_application_scores_every_variant_on_the_same_folds():
    app_X, app_y = make_application()
    recurrent = np.arange(0, 240, 2)  # metade dos clientes é recorrente
    beh_X, beh_y = make_behavioral(app_X, app_y, recurrent)
    folds = repeated_splits(beh_y, n_repeats=1)
    scores = history_versus_application(
        app_X, app_y, beh_X, beh_y, recurrent, folds, stack_splits=2
    )
    assert set(scores) == {
        "comportamental",
        "aplicacao_rl_662",
        "aplicacao_rl_3000",
        "aplicacao_rf_3000",
        "empilhado",
    }
    assert all(len(values) == 5 for values in scores.values())
    assert all(((values >= 0) & (values <= 1)).all() for values in scores.values())
    # Os agregados inventados carregam o alvo: o histórico tem de ajudar.
    assert scores["comportamental"].mean() > scores["aplicacao_rl_662"].mean()

    table = comparisons_table(
        scores, (("comportamental − aplicação", "comportamental", "aplicacao_rl_662"),), 0.25
    )
    assert table.loc[0, "folds"] == 5


def test_logistic_coefficients_rank_numeric_features_by_size():
    X, y = make_application()
    coefficients = logistic_coefficients(X, y, APP_NUMERIC, APP_CATEGORICAL)
    assert set(coefficients.index) == set(APP_NUMERIC)
    assert coefficients.index[0] == "idade_cnpj"
    assert coefficients["idade_cnpj"] < 0  # CNPJ mais velho, menos risco


def test_forest_permutation_importance_covers_every_column():
    X, y = make_application()
    folds = repeated_splits(y, n_repeats=1)[:2]
    importance = forest_permutation_importance(
        X, y, folds, APP_NUMERIC, APP_CATEGORICAL, n_repeats=2
    )
    assert set(importance.index) == set(APPLICATION_FEATURES)
    assert importance.index[0] == "idade_cnpj"

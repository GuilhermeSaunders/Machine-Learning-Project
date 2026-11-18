"""Testes das variáveis derivadas. Todos os valores são inventados, nunca dados reais."""

import math

import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from credit_risk.features import (
    CNAE_LEVELS,
    RareCategoryGrouper,
    interval_midpoint,
    is_state_capital,
    split_cnae,
)


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("(150, 250]", 200.0),  # formato das colunas: (a, b]
        ("(150-250]", 200.0),  # formato citado na documentação
        ("[0, 100)", 50.0),  # colchetes trocados também valem
        ("(0.5, 1.5]", 1.0),  # números com casas decimais
        ("(-10, -2]", -6.0),  # limites negativos
        (" ( 150 , 250 ] ", 200.0),  # espaços sobrando
        ("(2400, inf]", 2400.0),  # faixa aberta em cima: usa o limite conhecido
        ("(-inf, 100]", 100.0),  # faixa aberta embaixo: idem
    ],
)
def test_interval_midpoint_valid_labels(label, expected):
    result = interval_midpoint(pd.Series([label]))
    assert result.iloc[0] == pytest.approx(expected)


@pytest.mark.parametrize("label", [None, float("nan"), "", "abc", "(1, 2, 3]", "(-inf, inf]"])
def test_interval_midpoint_invalid_or_missing_becomes_nan(label):
    result = interval_midpoint(pd.Series([label], dtype=object))
    assert math.isnan(result.iloc[0])


def test_interval_midpoint_keeps_index_and_name():
    values = pd.Series(["(0, 10]", "(10, 20]"], index=[7, 3], name="idade_cnpj")
    result = interval_midpoint(values)
    assert list(result.index) == [7, 3]
    assert result.name == "idade_cnpj"
    assert result.dtype == "float64"


def test_interval_midpoint_preserves_order_of_bins():
    """A faixa aberta do topo precisa ficar acima das outras, senão a ordem se perde."""
    values = pd.Series(["(0, 100]", "(100, 2400]", "(2400, inf]"])
    result = interval_midpoint(values)
    assert result.is_monotonic_increasing


# --- CNAE -------------------------------------------------------------------------------------

# Níveis como a especificação da Praso define: o grupo tem 4 dígitos ("56.11").
LEVELS_5611201 = ("56", "56.11", "56.11-2", "56.11-2-01")
LEVELS_0111301 = ("01", "01.11", "01.11-3", "01.11-3-01")


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("56.11-2-01", LEVELS_5611201),  # formato da especificação
        ("5611-2/01", LEVELS_5611201),  # formato oficial do IBGE
        ("5611201", LEVELS_5611201),  # só dígitos
        (5611201, LEVELS_5611201),  # lido como número pelo pandas
        ("01.11-3-01", LEVELS_0111301),  # divisão com zero à esquerda
        (111301, LEVELS_0111301),  # número que perdeu o zero à esquerda
        (111301.0, LEVELS_0111301),  # idem, lido como decimal
        ("111301", LEVELS_0111301),  # texto só com dígitos que perdeu o zero
    ],
)
def test_split_cnae_valid_codes(code, expected):
    result = split_cnae(pd.Series([code], dtype=object))
    assert list(result.columns) == CNAE_LEVELS
    assert tuple(result.iloc[0]) == expected


@pytest.mark.parametrize(
    "code",
    [None, float("nan"), float("inf"), "", "abc", "56.11", "56.11-2-01-99", "56.11-2-0", 1.5],
)
def test_split_cnae_invalid_or_missing_becomes_na(code):
    result = split_cnae(pd.Series([code], dtype=object))
    assert result.iloc[0].isna().all()


def test_split_cnae_keeps_index_and_one_row_per_input():
    values = pd.Series(["56.11-2-01", None, "47.12-1-00"], index=[10, 20, 30])
    result = split_cnae(values)
    assert list(result.index) == [10, 20, 30]
    assert result.loc[30, "cnae_divisao"] == "47"
    assert result.loc[20].isna().all()


def test_split_cnae_levels_are_nested():
    """Cada nível começa com o código do nível acima: a hierarquia não pode se perder."""
    row = split_cnae(pd.Series(["56.11-2-01"])).iloc[0]
    assert row["cnae_grupo"].startswith(row["cnae_divisao"])
    assert row["cnae_classe"].startswith(row["cnae_grupo"])
    assert row["cnae_subclasse"].startswith(row["cnae_classe"])


# --- Categorias raras -------------------------------------------------------------------------


def test_rare_grouper_replaces_rare_categories():
    train = pd.DataFrame({"municipio": ["A", "A", "A", "B", "C", "C"]})
    result = RareCategoryGrouper(min_count=2).fit_transform(train)
    assert list(result["municipio"]) == ["A", "A", "A", "outros", "C", "C"]


def test_rare_grouper_keeps_category_exactly_at_min_count():
    train = pd.DataFrame({"x": ["A", "A", "B"]})
    result = RareCategoryGrouper(min_count=2).fit_transform(train)
    assert list(result["x"]) == ["A", "A", "outros"]


def test_rare_grouper_learns_only_from_fit_data():
    """O que é raro se decide no treino; no teste, categoria desconhecida vira "outros"."""
    train = pd.DataFrame({"x": ["A", "A", "B"]})
    test = pd.DataFrame({"x": ["B", "B", "B", "Z", "A"]})
    grouper = RareCategoryGrouper(min_count=2).fit(train)
    assert list(grouper.transform(test)["x"]) == ["outros", "outros", "outros", "outros", "A"]


def test_rare_grouper_keeps_missing_values_missing():
    train = pd.DataFrame({"x": ["A", "A", None, None, None]})
    result = RareCategoryGrouper(min_count=2).fit_transform(train)
    assert list(result["x"][:2]) == ["A", "A"]
    assert result["x"][2:].isna().all()


def test_rare_grouper_handles_each_column_separately():
    train = pd.DataFrame({"a": ["X", "X", "Y"], "b": ["Y", "Y", "X"]})
    result = RareCategoryGrouper(min_count=2).fit_transform(train)
    assert list(result["a"]) == ["X", "X", "outros"]
    assert list(result["b"]) == ["Y", "Y", "outros"]


def test_rare_grouper_custom_label_index_and_input_untouched():
    train = pd.DataFrame({"x": ["A", "A", "B"]}, index=[5, 6, 7])
    original = train.copy()
    result = RareCategoryGrouper(min_count=2, other_label="RARO").fit_transform(train)
    assert list(result["x"]) == ["A", "A", "RARO"]
    assert list(result.index) == [5, 6, 7]
    pd.testing.assert_frame_equal(train, original)


def test_rare_grouper_accepts_categorical_columns():
    frame = pd.DataFrame({"cidade": pd.Categorical(["A"] * 40 + ["B"] * 2)})
    result = RareCategoryGrouper(min_count=30).fit_transform(frame)
    assert (result["cidade"] == "outros").sum() == 2


def test_rare_grouper_transform_before_fit_raises_not_fitted_error():
    with pytest.raises(NotFittedError):
        RareCategoryGrouper().transform(pd.DataFrame({"x": ["A"]}))


def test_rare_grouper_works_inside_sklearn_pipeline():
    train = pd.DataFrame({"x": ["A", "A", "B", "C"]})
    pipe = make_pipeline(RareCategoryGrouper(min_count=2), OneHotEncoder())
    encoded = pipe.fit_transform(train)
    assert encoded.shape == (4, 2)  # só "A" e "outros" viram colunas


# --- Capital x interior -----------------------------------------------------------------------
# Nomes de cidades são públicos; nenhum cliente aparece aqui.


@pytest.mark.parametrize(
    ("uf", "municipio", "expected"),
    [
        ("PE", "RECIFE", True),
        ("PE", "Recife", True),  # maiúsculas e minúsculas
        ("PE", "  recife ", True),  # espaços sobrando
        ("PE", "OLINDA", False),  # outra cidade do mesmo estado
        ("PE", "CARUARU", False),
        ("SP", "SÃO PAULO", True),  # com acento
        ("SP", "SAO PAULO", True),  # sem acento
        ("MA", "São Luís", True),
        ("PE", "SAO PAULO", False),  # capital de outro estado
        ("pe", "recife", True),  # sigla em minúsculas
        ("DF", "BRASÍLIA", True),
    ],
)
def test_is_state_capital(uf, municipio, expected):
    result = is_state_capital(pd.Series([uf]), pd.Series([municipio]))
    assert bool(result.iloc[0]) is expected


@pytest.mark.parametrize(("uf", "municipio"), [(None, "RECIFE"), ("PE", None), ("XX", "RECIFE")])
def test_is_state_capital_unknown_becomes_na(uf, municipio):
    result = is_state_capital(pd.Series([uf], dtype=object), pd.Series([municipio], dtype=object))
    assert pd.isna(result.iloc[0])


def test_is_state_capital_keeps_index():
    uf = pd.Series(["PE", "PE"], index=[4, 9])
    municipio = pd.Series(["RECIFE", "OLINDA"], index=[4, 9])
    result = is_state_capital(uf, municipio)
    assert list(result.index) == [4, 9]
    assert result.dtype == "boolean"

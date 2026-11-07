"""Valida contagens e indicadores Serasa exclusivamente com entradas fictícias."""

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_index_equal

from credit_risk.serasa import build_serasa_count_features

NEGATIVES = "serasa_contagem_negativacoes"
PROTESTS = "serasa_contagem_protestos"
PARTNER = "serasa_socio_tem_negativacao"
COUNT_COLUMNS = [NEGATIVES, PROTESTS]


def make_customers(values, column=NEGATIVES):
    """Cria entrada fictícia sem coerção prévia dos valores em teste."""
    frame = pd.DataFrame({name: [0] * len(values) for name in [*COUNT_COLUMNS, PARTNER]})
    frame[column] = pd.Series(values, dtype=object)
    return frame


@pytest.mark.parametrize("column", COUNT_COLUMNS)
def test_normalizes_exact_counts_and_presence(column):
    values = [0, 1, 4.0, " 2 ", "3.0", np.int64(5), np.float64(6), Decimal("7"), "1e1"]
    result = build_serasa_count_features(make_customers(values, column))

    assert result[column].tolist() == [0, 1, 4, 2, 3, 5, 6, 7, 10]
    assert result[f"{column}_status"].tolist() == ["valid"] * len(values)
    indicator = "serasa_tem_negativacao" if column == NEGATIVES else "serasa_tem_protesto"
    assert result[indicator].tolist() == [0, 1, 1, 1, 1, 1, 1, 1, 1]


@pytest.mark.parametrize("column", [*COUNT_COLUMNS, PARTNER])
def test_missing_values_stay_unknown(column):
    values = [None, pd.NA, float("nan"), np.float64("nan"), Decimal("NaN"), pd.NaT]
    result = build_serasa_count_features(make_customers(values, column))

    assert result[column].isna().all()
    assert result[f"{column}_status"].tolist() == ["missing"] * len(values)
    if column in COUNT_COLUMNS:
        indicator = "serasa_tem_negativacao" if column == NEGATIVES else "serasa_tem_protesto"
        assert result[indicator].isna().all()


@pytest.mark.parametrize("column", COUNT_COLUMNS)
def test_invalid_counts_are_flagged_without_rounding_or_imputation(column):
    values = [
        -1,
        1.5,
        "2.5",
        float("inf"),
        float("-inf"),
        "",
        "   ",
        "NaN",
        "Infinity",
        "(0-5]",
        "not-a-number",
        True,
        np.bool_(False),
        2**63,
        str(2**63),
        [1, 2],
        {"count": 1},
        complex(1, 0),
    ]
    result = build_serasa_count_features(make_customers(values, column))

    assert result[column].isna().all()
    assert result[f"{column}_status"].tolist() == ["invalid"] * len(values)
    indicator = "serasa_tem_negativacao" if column == NEGATIVES else "serasa_tem_protesto"
    assert result[indicator].isna().all()


def test_zero_missing_and_invalid_remain_distinct():
    result = build_serasa_count_features(make_customers([0, None, -1]))

    assert result.loc[0, NEGATIVES] == 0
    assert result.loc[0, "serasa_tem_negativacao"] == 0
    assert result[NEGATIVES].isna().tolist() == [False, True, True]
    assert result[f"{NEGATIVES}_status"].tolist() == ["valid", "missing", "invalid"]


def test_large_exact_integers_do_not_lose_precision():
    values = [2**53 + 1, str(2**53 + 1), Decimal(2**63 - 1), str(2**63 - 1)]
    result = build_serasa_count_features(make_customers(values))

    assert result[NEGATIVES].tolist() == [2**53 + 1, 2**53 + 1, 2**63 - 1, 2**63 - 1]
    assert str(result[NEGATIVES].dtype) == "Int64"


def test_partner_accepts_only_binary_numbers_and_booleans():
    values = [False, True, np.bool_(True), 0, 1, "0", " 1 ", 0.0, "1.0", Decimal("1")]
    result = build_serasa_count_features(make_customers(values, PARTNER))

    assert result[PARTNER].tolist() == [0, 1, 1, 0, 1, 0, 1, 0, 1, 1]
    assert result[f"{PARTNER}_status"].tolist() == ["valid"] * len(values)


def test_partner_invalid_values_do_not_become_truthy():
    values = [2, -1, 0.5, "True", "False", "yes", "", "NaN", float("inf"), [1]]
    result = build_serasa_count_features(make_customers(values, PARTNER))

    assert result[PARTNER].isna().all()
    assert result[f"{PARTNER}_status"].tolist() == ["invalid"] * len(values)


def test_preserves_input_index_order_and_row_count():
    customers = make_customers([2, None, 0, -1])
    customers.index = pd.Index([8, 3, 8, 1], name="synthetic_index")
    customers["unrelated"] = "synthetic"
    original = customers.copy(deep=True)

    result = build_serasa_count_features(customers)

    assert_frame_equal(customers, original)
    assert_index_equal(result.index, customers.index)
    assert len(result) == len(customers)
    assert result[NEGATIVES].isna().tolist() == [False, True, False, True]
    assert result[NEGATIVES].dropna().tolist() == [2, 0]
    assert result.shape[1] == 8
    assert "unrelated" not in result


def test_features_are_independent_of_target():
    customers = make_customers([0, 2, None])
    expected = build_serasa_count_features(customers)
    customers["inadimplente"] = [0, 1, 0]
    assert_frame_equal(build_serasa_count_features(customers), expected)
    customers["inadimplente"] = [1, 0, 1]
    assert_frame_equal(build_serasa_count_features(customers), expected)


def test_nullable_input_columns_are_normalized_independently():
    customers = pd.DataFrame(
        {
            NEGATIVES: pd.array([0, 2, None, -1], dtype="Int64"),
            PROTESTS: pd.array([3, None, 0, 1.5], dtype="Float64"),
            PARTNER: pd.array([True, False, None, True], dtype="boolean"),
        }
    )
    result = build_serasa_count_features(customers)
    expected = pd.DataFrame(
        {
            NEGATIVES: pd.array([0, 2, None, None], dtype="Int64"),
            f"{NEGATIVES}_status": pd.array(
                ["valid", "valid", "missing", "invalid"], dtype="string"
            ),
            "serasa_tem_negativacao": pd.array([0, 1, None, None], dtype="Int8"),
            PROTESTS: pd.array([3, None, 0, None], dtype="Int64"),
            f"{PROTESTS}_status": pd.array(
                ["valid", "missing", "valid", "invalid"], dtype="string"
            ),
            "serasa_tem_protesto": pd.array([1, None, 0, None], dtype="Int8"),
            PARTNER: pd.array([1, 0, None, 1], dtype="Int8"),
            f"{PARTNER}_status": pd.array(["valid", "valid", "missing", "valid"], dtype="string"),
        }
    )

    assert_frame_equal(result, expected)


@pytest.mark.parametrize("column", [*COUNT_COLUMNS, PARTNER])
def test_missing_required_column_has_safe_error(column):
    customers = make_customers(["synthetic-secret"]).drop(columns=column)
    customers.index = ["synthetic-identifier"]

    with pytest.raises(ValueError) as error:
        build_serasa_count_features(customers)

    assert str(error.value) == f"Colunas obrigatórias ausentes: {column}"


def test_duplicate_column_names_have_safe_error():
    customers = make_customers([0])
    customers = pd.concat([customers, customers[[NEGATIVES]]], axis=1)

    with pytest.raises(ValueError, match="^As colunas de entrada devem ter nomes únicos.$"):
        build_serasa_count_features(customers)


def test_non_dataframe_input_has_safe_error():
    with pytest.raises(TypeError, match="^A entrada deve ser um DataFrame de clientes.$"):
        build_serasa_count_features({"synthetic-secret": [1]})


def test_empty_input_has_stable_schema_and_nullable_types():
    empty = build_serasa_count_features(make_customers([]))
    populated = build_serasa_count_features(make_customers([None]))

    assert empty.empty
    assert empty.columns.tolist() == populated.columns.tolist()
    assert empty.dtypes.equals(populated.dtypes)
    assert str(empty["serasa_tem_negativacao"].dtype) == "Int8"
    assert str(empty["serasa_tem_protesto"].dtype) == "Int8"
    assert str(empty[PARTNER].dtype) == "Int8"


def test_invalid_values_are_not_printed(capsys):
    result = build_serasa_count_features(make_customers(["synthetic-secret"]))

    assert result.loc[0, f"{NEGATIVES}_status"] == "invalid"
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""

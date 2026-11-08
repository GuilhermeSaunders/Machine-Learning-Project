"""Valida variáveis de credores Serasa exclusivamente com entradas fictícias."""

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_index_equal

from credit_risk.serasa import build_serasa_creditor_features, get_serasa_creditor_segments


def make_creditors(values):
    """Cria listas de credores fictícios, sem carregar arquivos de clientes."""
    return pd.DataFrame({"serasa_credores": pd.Series(values, dtype=object)})


def test_creditor_repetitions_count_companies_and_not_segment_presence():
    customers = make_creditors([" A , A, B ", "B", None, "A,,B"])
    result = build_serasa_creditor_features(customers, segments=["A", "B"])
    expected = pd.DataFrame(
        {
            "serasa_credores_observados": pd.array([3, 1, 0, None], dtype="Int64"),
            "serasa_segmentos_distintos": pd.array([2, 1, 0, None], dtype="Int64"),
            "serasa_credores_status": pd.array(
                ["valid", "valid", "missing", "invalid"], dtype="string"
            ),
            "serasa_tem_segmento_desconhecido": pd.array([0, 0, 0, None], dtype="Int8"),
            "serasa_segmento_A": pd.array([1, 0, 0, None], dtype="Int8"),
            "serasa_segmento_B": pd.array([1, 1, 0, None], dtype="Int8"),
        }
    )

    assert_frame_equal(result, expected)


def test_missing_creditors_mean_zero_observed_debts():
    values = [None, pd.NA, float("nan"), np.float64("nan"), Decimal("NaN"), pd.NaT]
    result = build_serasa_creditor_features(make_creditors(values), segments=["A"])

    assert result["serasa_credores_status"].tolist() == ["missing"] * len(values)
    assert (result.drop(columns="serasa_credores_status") == 0).all().all()


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "A,,B",
        ",A",
        "A,",
        "A, ,B",
        "A,B,C,D,E,F",
        "A,A,A,A,A,A",
        ["A"],
        {"A": 1},
        0,
        True,
    ],
)
def test_invalid_creditor_list_is_not_partially_counted(value):
    result = build_serasa_creditor_features(make_creditors([value]), segments=["A", "B"])

    assert result.loc[0, "serasa_credores_status"] == "invalid"
    assert result.drop(columns="serasa_credores_status").isna().all().all()


def test_five_creditors_are_kept_even_when_segments_repeat():
    result = build_serasa_creditor_features(make_creditors(["A,A,A,A,A"]), segments=["A"])

    assert result.loc[0, "serasa_credores_observados"] == 5
    assert result.loc[0, "serasa_segmentos_distintos"] == 1
    assert result.loc[0, "serasa_segmento_A"] == 1
    assert result.loc[0, "serasa_credores_status"] == "valid"


def test_creditor_vocabulary_is_sorted_and_ignores_whole_invalid_lists():
    customers = make_creditors([" B, A,A ", "C", None, "D,,E", "F,G,H,I,J,K"])
    original = customers.copy(deep=True)

    assert get_serasa_creditor_segments(customers) == ("A", "B", "C")
    assert_frame_equal(customers, original)


def test_creditor_vocabulary_preserves_accents_and_case():
    customers = make_creditors([" Comércio , comércio, Distribuição "])
    vocabulary = get_serasa_creditor_segments(customers)
    result = build_serasa_creditor_features(customers, segments=vocabulary)

    assert set(vocabulary) == {"Comércio", "comércio", "Distribuição"}
    assert result.loc[0, "serasa_segmentos_distintos"] == 3
    assert result.loc[0, "serasa_segmento_Comércio"] == 1
    assert result.loc[0, "serasa_segmento_comércio"] == 1


def test_unknown_segments_do_not_change_schema_or_observed_counts():
    training = make_creditors(["B,A"])
    validation = make_creditors(["A,C,C", "C", None])
    vocabulary = get_serasa_creditor_segments(training)
    train_features = build_serasa_creditor_features(training, segments=vocabulary)
    result = build_serasa_creditor_features(validation, segments=vocabulary)

    assert result.columns.equals(train_features.columns)
    assert result.dtypes.equals(train_features.dtypes)
    assert "serasa_segmento_C" not in result
    assert result["serasa_credores_observados"].tolist() == [3, 1, 0]
    assert result["serasa_segmentos_distintos"].tolist() == [2, 1, 0]
    assert result["serasa_tem_segmento_desconhecido"].tolist() == [1, 1, 0]
    assert result["serasa_segmento_A"].tolist() == [1, 0, 0]


def test_explicit_vocabulary_controls_column_order_and_trims_spaces():
    result = build_serasa_creditor_features(make_creditors(["A,B"]), segments=[" B ", "A"])

    assert result.columns[-2:].tolist() == ["serasa_segmento_B", "serasa_segmento_A"]


def test_empty_vocabulary_marks_all_present_segments_as_unknown():
    result = build_serasa_creditor_features(make_creditors(["A,A", None]), segments=[])

    assert result.shape[1] == 4
    assert result["serasa_credores_observados"].tolist() == [2, 0]
    assert result["serasa_tem_segmento_desconhecido"].tolist() == [1, 0]


@pytest.mark.parametrize("segments", ["A", {"A"}, None, 1])
def test_unordered_or_nonsequence_vocabulary_has_safe_error(segments):
    with pytest.raises(TypeError) as error:
        build_serasa_creditor_features(make_creditors(["synthetic-secret"]), segments=segments)

    assert str(error.value) == "Os segmentos devem ser uma sequência ordenada de textos."


@pytest.mark.parametrize("segments", [[""], [" "], ["A,B"], [1], [None]])
def test_invalid_vocabulary_items_have_safe_error(segments):
    with pytest.raises(ValueError) as error:
        build_serasa_creditor_features(make_creditors(["synthetic-secret"]), segments=segments)

    assert str(error.value) == "Cada segmento deve ser um texto não vazio e sem vírgulas."


def test_duplicate_vocabulary_items_after_trimming_are_rejected():
    with pytest.raises(ValueError) as error:
        build_serasa_creditor_features(make_creditors(["A"]), segments=["A", " A "])

    assert str(error.value) == (
        "Os segmentos devem ser únicos após remover espaços nas extremidades."
    )


def test_creditor_features_preserve_input_index_order_and_ignore_target():
    customers = make_creditors(["B,A", None, "A,A", "A,,B"])
    customers.index = pd.Index([8, 3, 8, 1], name="synthetic_index")
    original = customers.copy(deep=True)
    expected = build_serasa_creditor_features(customers, segments=["A", "B"])

    assert_frame_equal(customers, original)
    assert_index_equal(expected.index, customers.index)
    assert len(expected) == len(customers)
    assert expected["serasa_credores_observados"].dropna().tolist() == [2, 0, 2]
    customers["inadimplente"] = [0, 1, 0, 1]
    assert_frame_equal(build_serasa_creditor_features(customers, segments=["A", "B"]), expected)
    customers["inadimplente"] = [1, 0, 1, 0]
    assert_frame_equal(build_serasa_creditor_features(customers, segments=["A", "B"]), expected)
    assert get_serasa_creditor_segments(customers) == ("A", "B")


def test_empty_creditor_input_has_stable_schema():
    empty = build_serasa_creditor_features(make_creditors([]), segments=["A"])
    populated = build_serasa_creditor_features(make_creditors([None]), segments=["A"])

    assert empty.empty
    assert empty.columns.equals(populated.columns)
    assert empty.dtypes.equals(populated.dtypes)
    assert get_serasa_creditor_segments(make_creditors([])) == ()


def test_creditor_string_dtype_handles_nulls():
    customers = pd.DataFrame({"serasa_credores": pd.array(["A", None], dtype="string")})
    result = build_serasa_creditor_features(customers, segments=["A"])

    assert result["serasa_credores_observados"].tolist() == [1, 0]
    assert result["serasa_credores_status"].tolist() == ["valid", "missing"]


@pytest.mark.parametrize(
    "operation", [get_serasa_creditor_segments, build_serasa_creditor_features]
)
def test_creditor_operations_validate_structure_without_disclosing_values(operation):
    arguments = {"segments": ["A"]} if operation is build_serasa_creditor_features else {}
    with pytest.raises(TypeError, match="^A entrada deve ser um DataFrame de clientes.$"):
        operation({"synthetic-secret": [1]}, **arguments)
    with pytest.raises(ValueError, match="^Colunas obrigatórias ausentes: serasa_credores$"):
        operation(pd.DataFrame({"other": ["synthetic-secret"]}), **arguments)
    duplicate = pd.DataFrame([["synthetic-secret", "A"]], columns=["serasa_credores"] * 2)
    with pytest.raises(ValueError, match="^As colunas de entrada devem ter nomes únicos.$"):
        operation(duplicate, **arguments)


def test_creditor_operations_do_not_print_values(capsys):
    customers = make_creditors(["synthetic-secret,,A"])
    build_serasa_creditor_features(customers, segments=["A"])
    assert get_serasa_creditor_segments(customers) == ()

    captured = capsys.readouterr()
    assert captured.out == captured.err == ""

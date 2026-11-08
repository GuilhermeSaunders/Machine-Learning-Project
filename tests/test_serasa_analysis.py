"""Confere denominadores e comparações Serasa usando somente clientes fictícios."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from credit_risk.serasa_analysis import summarize_serasa


def make_analysis_customers():
    return pd.DataFrame(
        {
            "id_cliente": [f"synthetic-{number}" for number in range(6)],
            "inadimplente": [0, 1, 1, 0, None, "invalid"],
            "serasa_contagem_negativacoes": [0, 1, 1, 0, 2, -1],
            "serasa_contagem_protestos": [0, 0, 2, 1, None, -1],
            "serasa_socio_tem_negativacao": [0, 1, 1, 0, None, 2],
            "serasa_credores": [None, "A,A,B", "A", "B", None, "A,,B"],
        }
    )


def test_overview_counts_valid_missing_and_invalid_targets_separately():
    tables = summarize_serasa(make_analysis_customers())
    row = tables["overview"].loc["Todos"]

    assert row["customers"] == 6
    assert row["valid_targets"] == 4
    assert row["missing_targets"] == 1
    assert row["invalid_targets"] == 1
    assert row["defaults"] == 2
    assert row["default_rate"] == 0.5
    assert row["difference_pp"] == 0


def test_presence_uses_valid_targets_and_same_general_reference():
    table = summarize_serasa(make_analysis_customers())["negativation_presence"]

    assert table.loc["Não", "customers"] == 2
    assert table.loc["Não", "default_rate"] == 0
    assert table.loc["Sim", "customers"] == 3
    assert table.loc["Sim", "valid_targets"] == 2
    assert table.loc["Sim", "default_rate"] == 1
    assert table.loc["Sim", "difference_pp"] == 50
    assert (table["baseline_rate"] == 0.5).all()
    assert table.loc["Inválido", "invalid_targets"] == 1
    assert pd.isna(table.loc["Inválido", "default_rate"])


def test_baseline_includes_valid_target_even_when_predictor_is_invalid():
    customers = make_analysis_customers()
    customers.loc[5, "inadimplente"] = 1
    tables = summarize_serasa(customers)

    assert tables["overview"].loc["Todos", "default_rate"] == 3 / 5
    assert tables["negativation_presence"].loc["Inválido", "default_rate"] == 1
    assert (tables["negativation_presence"]["baseline_rate"] == 3 / 5).all()


def test_count_bands_are_fixed_and_keep_empty_missing_and_invalid_groups():
    customers = make_analysis_customers()
    customers["serasa_contagem_negativacoes"] = [0, 1, 2, 4, 5, None]
    table = summarize_serasa(customers)["negativation_count"]

    assert table.index.tolist() == ["0", "1", "2–4", "5+", "Ausente", "Inválido"]
    assert table["customers"].tolist() == [1, 1, 2, 1, 1, 0]
    assert table.loc["2–4", "default_rate"] == 0.5
    assert pd.isna(table.loc["5+", "default_rate"])
    assert table.loc["Ausente", "invalid_targets"] == 1


def test_quality_and_unknown_predictors_are_not_hidden():
    tables = summarize_serasa(make_analysis_customers())
    quality = tables["quality"]

    assert quality.loc["inadimplente"].to_dict() == {
        "valid": 4,
        "missing": 1,
        "invalid": 1,
        "total": 6,
    }
    assert quality.loc["serasa_credores", "missing"] == 2
    assert quality.loc["serasa_credores", "invalid"] == 1
    assert tables["protest_presence"].loc["Ausente", "customers"] == 1
    assert tables["partner_negativation"].loc["Inválido", "customers"] == 1


def test_creditor_repetitions_do_not_duplicate_customers_or_targets():
    tables = summarize_serasa(make_analysis_customers())
    segments = tables["creditor_segments"]

    assert segments.loc[("A", "Sim"), "customers"] == 2
    assert segments.loc[("A", "Sim"), "defaults"] == 2
    assert segments.loc[("B", "Sim"), "customers"] == 2
    assert segments.loc[("B", "Sim"), "default_rate"] == 0.5
    assert segments.xs("A")["customers"].sum() == 6
    assert segments.xs("B")["customers"].sum() == 6
    assert tables["creditor_count"].loc["3", "customers"] == 1
    assert tables["creditor_segment_count"].loc["2", "customers"] == 1


def test_null_creditors_belong_to_zero_and_not_unknown():
    tables = summarize_serasa(make_analysis_customers())

    assert tables["creditor_count"].loc["0", "customers"] == 2
    assert tables["creditor_count"].loc["Inválido", "customers"] == 1
    assert tables["creditor_count"]["customers"].sum() == 6
    assert tables["creditor_segments"].loc[("A", "Não"), "customers"] == 3


def test_explicit_vocabulary_reports_unknown_segments_without_new_columns():
    tables = summarize_serasa(make_analysis_customers(), creditor_segments=["A"])

    assert tables["creditor_segments"].index.get_level_values("segment").unique().tolist() == ["A"]
    assert tables["creditor_unknown_segment"].loc["Sim", "customers"] == 2


def test_small_group_flag_uses_valid_support_without_dropping_groups():
    table = summarize_serasa(make_analysis_customers(), min_group_size=3)["negativation_presence"]

    assert table.loc["Sim", "customers"] == 3
    assert bool(table.loc["Sim", "small_group"])
    assert table["customers"].sum() == 6


def test_repeated_dataframe_index_does_not_multiply_customers_or_change_input():
    customers = make_analysis_customers()
    expected = summarize_serasa(customers)
    customers.index = [8, 3, 8, 3, 1, 1]
    original = customers.copy(deep=True)
    actual = summarize_serasa(customers)

    assert_frame_equal(customers, original)
    for key in expected:
        assert_frame_equal(actual[key], expected[key])


@pytest.mark.parametrize("target", [None, "invalid"])
def test_no_valid_targets_produces_undefined_rates(target):
    customers = make_analysis_customers()
    customers["inadimplente"] = target
    tables = summarize_serasa(customers)

    for key, table in tables.items():
        if key != "quality":
            assert table["default_rate"].isna().all()
            assert table["baseline_rate"].isna().all()


def test_binary_target_representations_and_booleans_are_supported():
    customers = make_analysis_customers()
    customers["inadimplente"] = [True, False, "1", "0.0", None, "False"]
    row = summarize_serasa(customers)["overview"].loc["Todos"]

    assert row["default_rate"] == 0.5
    assert row["valid_targets"] == 4
    assert row["invalid_targets"] == 1


def test_empty_customers_and_empty_vocabulary_have_stable_summaries():
    tables = summarize_serasa(make_analysis_customers().iloc[:0])

    assert tables["overview"].loc["Todos", "customers"] == 0
    assert pd.isna(tables["overview"].loc["Todos", "default_rate"])
    assert tables["creditor_segments"].empty
    assert tables["creditor_segments"].index.names == ["segment", "group"]
    assert (tables["quality"]["total"] == 0).all()
    assert summarize_serasa(make_analysis_customers(), creditor_segments=[])[
        "creditor_segments"
    ].empty


@pytest.mark.parametrize("identifier", [None, ["synthetic-secret"]])
def test_missing_or_nonscalar_identifiers_have_safe_errors(identifier):
    customers = make_analysis_customers()
    customers["id_cliente"] = customers["id_cliente"].astype(object)
    customers.at[0, "id_cliente"] = identifier

    with pytest.raises(ValueError) as error:
        summarize_serasa(customers)

    assert "synthetic-secret" not in str(error.value)


def test_duplicate_identifiers_are_rejected_without_revealing_values():
    customers = make_analysis_customers()
    customers.loc[1, "id_cliente"] = customers.loc[0, "id_cliente"]

    with pytest.raises(ValueError, match="^id_cliente deve ser único;"):
        summarize_serasa(customers)


@pytest.mark.parametrize("support", [0, -1, True, 1.5, "30"])
def test_invalid_minimum_support_is_rejected(support):
    with pytest.raises((TypeError, ValueError), match="suporte mínimo"):
        summarize_serasa(make_analysis_customers(), min_group_size=support)


def test_missing_columns_and_non_dataframe_inputs_have_safe_errors():
    with pytest.raises(ValueError, match="^Colunas obrigatórias ausentes: inadimplente$"):
        summarize_serasa(make_analysis_customers().drop(columns="inadimplente"))
    with pytest.raises(TypeError, match="^A entrada deve ser um DataFrame"):
        summarize_serasa(["synthetic-secret"])


def test_summary_prints_nothing_and_contains_no_customer_identifiers(capsys):
    tables = summarize_serasa(make_analysis_customers())

    assert all("id_cliente" not in table.columns for table in tables.values())
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""

"""Confere taxas por presença e faixa de iFood/Google Maps usando somente clientes fictícios."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from credit_risk.platforms_analysis import summarize_platforms


def make_customers():
    # Mesmos seis clientes fictícios de tests/test_platforms.py, agora com alvo.
    return pd.DataFrame(
        {
            "id_cliente": [f"synthetic-{number}" for number in range(6)],
            "inadimplente": [0, 1, 0, 0, 1, 1],
            "ifood_contagem_avaliacoes": [None, "5", None, "120", "0", "-1"],
            "ifood_faixa_preco": [None, "$$", None, "$$$", "$", "abc"],
            "google_maps_avaliacao": [None, None, "4.0", "4.6", "3.5", "7"],
            "google_maps_contagem_avaliacoes": [None, None, "30", "200", "9", "2.5"],
            "google_maps_tem_website": [None, None, "0", "1", "1", "2"],
        }
    )


def test_overview_has_the_general_reference():
    row = summarize_platforms(make_customers())["overview"].loc["Todos"]

    assert row["customers"] == 6
    assert row["valid_targets"] == 6
    assert row["defaults"] == 3
    assert row["default_rate"] == 0.5


def test_ifood_presence_compares_who_is_in_with_who_is_not():
    table = summarize_platforms(make_customers())["ifood_presence"]

    assert table.loc["Não", "customers"] == 2
    assert table.loc["Não", "default_rate"] == 0
    assert table.loc["Não", "difference_pp"] == -50
    assert table.loc["Sim", "customers"] == 4
    assert table.loc["Sim", "defaults"] == 3
    assert table.loc["Sim", "default_rate"] == 0.75
    assert table.loc["Sim", "difference_pp"] == 25
    assert (table["baseline_rate"] == 0.5).all()


def test_google_maps_presence_and_groups_partition_the_customers():
    tables = summarize_platforms(make_customers())

    maps = tables["google_maps_presence"]
    assert maps.loc["Não", "default_rate"] == 0.5
    assert maps.loc["Sim", "default_rate"] == 0.5
    for key, table in tables.items():
        assert table["customers"].sum() == 6, key


def test_website_separates_no_website_from_outside_google_maps():
    table = summarize_platforms(make_customers())["google_maps_website"]

    assert table.loc["Ausente", "customers"] == 2
    assert table.loc["Ausente", "default_rate"] == 0.5
    assert table.loc["Não", "customers"] == 1
    assert table.loc["Não", "default_rate"] == 0
    assert table.loc["Sim", "default_rate"] == 0.5
    assert table.loc["Inválido", "default_rate"] == 1


def test_band_tables_keep_empty_groups_in_the_declared_order():
    table = summarize_platforms(make_customers())["google_maps_rating_band"]

    assert list(table.index) == ["<3,5", "3,5–4,2", "4,2–4,6", "≥4,6", "Ausente", "Inválido"]
    assert table.loc["<3,5", "customers"] == 0
    assert pd.isna(table.loc["<3,5", "default_rate"])
    assert table.loc["3,5–4,2", "customers"] == 2
    assert table.loc["3,5–4,2", "default_rate"] == 0.5


def test_invalid_and_missing_targets_stay_out_of_the_denominator():
    customers = make_customers()
    customers["inadimplente"] = [0, 1, None, "invalid", 1, 1]

    tables = summarize_platforms(customers)

    assert tables["overview"].loc["Todos", "valid_targets"] == 4
    assert tables["overview"].loc["Todos", "missing_targets"] == 1
    assert tables["overview"].loc["Todos", "invalid_targets"] == 1
    assert tables["overview"].loc["Todos", "default_rate"] == 0.75
    assert tables["ifood_presence"].loc["Não", "valid_targets"] == 1


def test_small_groups_are_flagged_not_removed():
    table = summarize_platforms(make_customers(), min_group_size=3)["ifood_presence"]

    assert table["small_group"].tolist() == [True, False]
    assert table["customers"].tolist() == [2, 4]


def test_does_not_modify_input():
    customers = make_customers()
    original = customers.copy(deep=True)

    summarize_platforms(customers)

    assert_frame_equal(customers, original)


def test_rejects_missing_columns_without_exposing_values():
    customers = make_customers().drop(columns=["ifood_faixa_preco"])

    with pytest.raises(ValueError, match="ifood_faixa_preco"):
        summarize_platforms(customers)


def test_rejects_duplicate_or_missing_identifiers():
    duplicated = make_customers()
    duplicated.loc[1, "id_cliente"] = "synthetic-0"
    with pytest.raises(ValueError, match="único"):
        summarize_platforms(duplicated)

    missing = make_customers()
    missing.loc[1, "id_cliente"] = None
    with pytest.raises(ValueError, match="ausentes"):
        summarize_platforms(missing)


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, "30"])
def test_rejects_invalid_minimum_support(bad):
    with pytest.raises((TypeError, ValueError)):
        summarize_platforms(make_customers(), min_group_size=bad)

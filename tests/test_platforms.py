"""Valida presença e faixas de iFood/Google Maps exclusivamente com clientes fictícios."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_index_equal

from credit_risk.platforms import PLATFORM_COLUMNS, build_platform_bands, build_platform_presence

IFOOD_COUNT = "ifood_contagem_avaliacoes"
IFOOD_PRICE = "ifood_faixa_preco"
MAPS_RATING = "google_maps_avaliacao"
MAPS_COUNT = "google_maps_contagem_avaliacoes"
MAPS_WEBSITE = "google_maps_tem_website"


def make_customers():
    """Seis clientes fictícios; valores em texto imitam a leitura do CSV como string."""
    return pd.DataFrame(
        {
            # 0: fora das duas; 1: só iFood; 2: só Maps (sem site); 3: nas duas;
            # 4: nas duas, nas faixas de fronteira; 5: valores inválidos.
            IFOOD_COUNT: [None, "5", None, "120", "0", "-1"],
            IFOOD_PRICE: [None, "$$", None, "$$$", "$", "abc"],
            MAPS_RATING: [None, None, "4.0", "4.6", "3.5", "7"],
            MAPS_COUNT: [None, None, "30", "200", "9", "2.5"],
            MAPS_WEBSITE: [None, None, "0", "1", "1", "2"],
        }
    )


def test_presence_is_one_when_any_column_of_the_platform_is_filled():
    result = build_platform_presence(make_customers())

    assert list(result.columns) == ["esta_no_ifood", "esta_no_google_maps"]
    assert result["esta_no_ifood"].tolist() == [0, 1, 0, 1, 1, 1]
    assert result["esta_no_google_maps"].tolist() == [0, 0, 1, 1, 1, 1]
    assert str(result["esta_no_ifood"].dtype) == "Int8"


def test_website_zero_is_still_presence_on_google_maps():
    customers = pd.DataFrame(
        {
            IFOOD_COUNT: [None],
            IFOOD_PRICE: [None],
            MAPS_RATING: [None],
            MAPS_COUNT: [None],
            MAPS_WEBSITE: [0],
        }
    )

    assert build_platform_presence(customers)["esta_no_google_maps"].tolist() == [1]


def test_presence_preserves_index_and_does_not_change_input():
    customers = make_customers()
    customers.index = [10, 20, 30, 40, 50, 60]
    original = customers.copy(deep=True)

    result = build_platform_presence(customers)

    assert_index_equal(result.index, customers.index)
    assert_frame_equal(customers, original)


def test_bands_group_values_and_separate_missing_from_invalid():
    result = build_platform_bands(make_customers())

    assert result["ifood_preco_faixa"].astype(str).tolist() == [
        "Ausente",
        "$$",
        "Ausente",
        "$$$",
        "$",
        "Inválido",
    ]
    assert result["ifood_avaliacoes_faixa"].astype(str).tolist() == [
        "Ausente",
        "1–9",
        "Ausente",
        "50–199",
        "0",
        "Inválido",
    ]
    assert result["google_maps_nota_faixa"].astype(str).tolist() == [
        "Ausente",
        "Ausente",
        "3,5–4,2",
        "≥4,6",
        "3,5–4,2",
        "Inválido",
    ]
    assert result["google_maps_avaliacoes_faixa"].astype(str).tolist() == [
        "Ausente",
        "Ausente",
        "10–49",
        "200+",
        "1–9",
        "Inválido",
    ]
    assert result["google_maps_website_grupo"].astype(str).tolist() == [
        "Ausente",
        "Ausente",
        "Não",
        "Sim",
        "Sim",
        "Inválido",
    ]


@pytest.mark.parametrize(
    ("rating", "expected"),
    [
        ("0", "<3,5"),
        ("3.49", "<3,5"),
        ("3.5", "3,5–4,2"),
        ("4.19", "3,5–4,2"),
        ("4.2", "4,2–4,6"),
        ("4.59", "4,2–4,6"),
        ("4,6", "≥4,6"),
        ("5", "≥4,6"),
        ("(0, 5]", "<3,5"),
        ("(3, 4]", "3,5–4,2"),
        ("(4, 5]", "4,2–4,6"),
        ("(4, 6]", "Inválido"),
        ("5.1", "Inválido"),
        ("-0.1", "Inválido"),
        ("nota", "Inválido"),
    ],
)
def test_rating_band_edges_use_half_open_intervals(rating, expected):
    customers = make_customers().iloc[:1].copy()
    customers[MAPS_RATING] = [rating]

    assert build_platform_bands(customers)["google_maps_nota_faixa"].astype(str).tolist() == [
        expected
    ]


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        ("0", "0"),
        ("1", "1–9"),
        ("9", "1–9"),
        ("10", "10–49"),
        ("49", "10–49"),
        ("50", "50–199"),
        ("199.0", "50–199"),
        ("200", "200+"),
        # Intervalos viram ponto médio: (0, 5] -> 2,5; (5, 10] -> 7,5; (10, 20] -> 15.
        ("(0, 5]", "1–9"),
        ("(5, 10]", "1–9"),
        ("(10, 20]", "10–49"),
        ("(150-250]", "200+"),
        ("(250-150]", "Inválido"),
        ("(abc, 5]", "Inválido"),
    ],
)
def test_count_band_edges(count, expected):
    customers = make_customers().iloc[:1].copy()
    customers[MAPS_COUNT] = [count]

    assert build_platform_bands(customers)["google_maps_avaliacoes_faixa"].astype(str).tolist() == [
        expected
    ]


def test_bands_are_ordered_categoricals_with_stable_categories():
    result = build_platform_bands(make_customers().iloc[:1])

    for column in result.columns:
        assert result[column].dtype.ordered
    # Categorias vazias permanecem: o esquema não depende da população.
    assert "200+" in result["google_maps_avaliacoes_faixa"].cat.categories


def test_bands_preserve_index_and_do_not_change_input():
    customers = make_customers()
    customers.index = [10, 20, 30, 40, 50, 60]
    original = customers.copy(deep=True)

    result = build_platform_bands(customers)

    assert_index_equal(result.index, customers.index)
    assert_frame_equal(customers, original)


@pytest.mark.parametrize("function", [build_platform_presence, build_platform_bands])
@pytest.mark.parametrize("column", PLATFORM_COLUMNS)
def test_missing_column_names_only_the_column(function, column):
    customers = make_customers().drop(columns=[column])

    with pytest.raises(ValueError, match=column):
        function(customers)


@pytest.mark.parametrize("function", [build_platform_presence, build_platform_bands])
def test_rejects_non_dataframe(function):
    with pytest.raises(TypeError):
        function([1, 2, 3])

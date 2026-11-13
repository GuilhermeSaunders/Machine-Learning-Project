"""Testes dos agregados de pedidos. Todos usam pedidos inventados."""

import math

import pandas as pd
import pytest

from credit_risk.orders import aggregate_orders, to_number


def make_orders(rows: list[tuple]) -> pd.DataFrame:
    """Cada linha: (id_pedido, id_cliente, valor, atraso, data_entrega)."""
    frame = pd.DataFrame(
        rows, columns=["id_pedido", "id_cliente", "valor", "atraso", "data_entrega"]
    )
    frame["data_entrega"] = pd.to_datetime(frame["data_entrega"])
    return frame


# Cliente 1: três pedidos em ordem de data. O último (id 3) é o único com atraso.
THREE_ORDERS = [
    (1, 1, "(0, 100]", "0", "2025-01-10"),  # valor 50, em dia
    (2, 1, "(100, 300]", "0", "2025-02-10"),  # valor 200, em dia
    (3, 1, "(300, 500]", "(0, 10]", "2025-03-10"),  # valor 400, atraso 5
]


# --- conversão de texto em número ---------------------------------------------------------------


def test_to_number_accepts_plain_numbers_ranges_and_open_ranges():
    values = pd.Series(["0", "(5, 15]", "(5-15]", "(30, inf]", "abc", None])
    result = to_number(values)
    assert result.iloc[:4].tolist() == [0.0, 10.0, 10.0, 30.0]
    assert result.iloc[4:].isna().all()  # não reconhecido e nulo viram NaN


def test_to_number_accepts_a_column_that_is_already_numeric():
    assert to_number(pd.Series([0.0, 2.5, None])).iloc[:2].tolist() == [0.0, 2.5]


# --- agregados ----------------------------------------------------------------------------------


def test_aggregates_use_every_order_when_the_last_one_is_kept():
    result = aggregate_orders(make_orders(THREE_ORDERS), exclude_last_order=False)
    row = result.loc[1]
    assert row["n_pedidos"] == 3
    assert row["valor_min"] == 50
    assert row["valor_medio"] == pytest.approx((50 + 200 + 400) / 3)
    assert row["valor_mediano"] == 200
    assert row["valor_max"] == 400
    assert row["atraso_medio"] == pytest.approx(5 / 3)
    assert row["atraso_max"] == 5
    assert row["prop_atrasos"] == pytest.approx(1 / 3)


def test_the_last_order_is_left_out_by_default():
    result = aggregate_orders(make_orders(THREE_ORDERS))
    row = result.loc[1]
    assert row["n_pedidos"] == 2
    assert row["valor_max"] == 200  # o pedido de valor 400 era o último
    assert row["atraso_max"] == 0
    assert row["prop_atrasos"] == 0


def test_changing_the_last_order_does_not_change_the_aggregates_by_default():
    # O teste que protege contra vazamento: o último pedido não pode influenciar nada.
    changed = [*THREE_ORDERS[:2], (3, 1, "(500, inf]", "(30, inf]", "2025-03-10")]
    before = aggregate_orders(make_orders(THREE_ORDERS))
    after = aggregate_orders(make_orders(changed))
    pd.testing.assert_frame_equal(before, after)


def test_changing_the_last_order_does_change_the_aggregates_when_it_is_kept():
    changed = [*THREE_ORDERS[:2], (3, 1, "(500, inf]", "(30, inf]", "2025-03-10")]
    before = aggregate_orders(make_orders(THREE_ORDERS), exclude_last_order=False)
    after = aggregate_orders(make_orders(changed), exclude_last_order=False)
    assert before.loc[1, "atraso_max"] != after.loc[1, "atraso_max"]


def test_last_order_is_decided_by_date_and_not_by_row_order_or_id():
    # O id 2 é o mais recente, mesmo aparecendo no meio da tabela e tendo id menor que o 3.
    rows = [
        (1, 1, "(0, 100]", "0", "2025-01-01"),
        (2, 1, "(900, 1000]", "(40, 50]", "2025-03-01"),
        (3, 1, "(100, 300]", "0", "2025-02-01"),
    ]
    result = aggregate_orders(make_orders(rows))
    assert result.loc[1, "n_pedidos"] == 2
    assert result.loc[1, "valor_max"] == 200  # o pedido de valor ~950 saiu


def test_a_tie_on_the_date_is_broken_by_the_larger_order_id():
    rows = [
        (7, 1, "(0, 100]", "0", "2025-01-01"),
        (9, 1, "(900, 1000]", "(40, 50]", "2025-01-01"),
        (8, 1, "(100, 300]", "0", "2025-01-01"),
    ]
    result = aggregate_orders(make_orders(rows))
    assert result.loc[1, "n_pedidos"] == 2
    assert result.loc[1, "atraso_max"] == 0  # o pedido 9, com atraso, saiu


def test_an_order_without_a_date_counts_as_the_oldest():
    rows = [
        (1, 1, "(900, 1000]", "(40, 50]", None),
        (2, 1, "(0, 100]", "0", "2025-01-01"),
        (3, 1, "(100, 300]", "0", "2025-02-01"),
    ]
    result = aggregate_orders(make_orders(rows))
    # O pedido 3 (data mais recente) saiu; o sem data continua na conta.
    assert result.loc[1, "n_pedidos"] == 2
    assert result.loc[1, "valor_max"] == 950


def test_clients_with_a_single_order_have_no_history_and_are_absent():
    rows = [
        (1, 1, "(0, 100]", "0", "2025-01-01"),
        *[(i, 2, "(0, 100]", "0", f"2025-01-0{i}") for i in (2, 3)],
    ]
    assert aggregate_orders(make_orders(rows)).index.tolist() == [2]
    assert aggregate_orders(make_orders(rows), exclude_last_order=False).index.tolist() == [1, 2]


def test_unknown_delay_is_left_out_of_the_share_of_late_orders():
    rows = [
        (1, 1, "(0, 100]", "0", "2025-01-01"),
        (2, 1, "(0, 100]", None, "2025-01-02"),
        (3, 1, "(0, 100]", "(0, 10]", "2025-01-03"),
    ]
    row = aggregate_orders(make_orders(rows), exclude_last_order=False).loc[1]
    assert row["prop_atrasos"] == pytest.approx(1 / 2)  # 1 atrasado entre os 2 com atraso conhecido
    assert row["atraso_medio"] == pytest.approx(2.5)


def test_a_client_whose_delays_are_all_unknown_has_no_share():
    rows = [(1, 1, "(0, 100]", None, "2025-01-01"), (2, 1, "(0, 100]", None, "2025-01-02")]
    row = aggregate_orders(make_orders(rows), exclude_last_order=False).loc[1]
    assert math.isnan(row["prop_atrasos"])
    assert math.isnan(row["atraso_medio"])


def test_result_does_not_depend_on_the_input_order():
    shuffled = THREE_ORDERS[::-1]
    pd.testing.assert_frame_equal(
        aggregate_orders(make_orders(THREE_ORDERS)), aggregate_orders(make_orders(shuffled))
    )


def test_input_table_is_not_modified():
    orders = make_orders(THREE_ORDERS)
    before = orders.copy()
    aggregate_orders(orders)
    pd.testing.assert_frame_equal(orders, before)


def test_result_has_one_row_per_client_indexed_by_client_id():
    rows = [
        *[(i, 10, "(0, 100]", "0", f"2025-01-0{i}") for i in (1, 2, 3)],
        *[(i, 20, "(0, 100]", "0", f"2025-01-{i}") for i in (4, 5, 6)],
    ]
    result = aggregate_orders(make_orders(rows))
    assert result.index.name == "id_cliente"
    assert result.index.tolist() == [10, 20]


# --- erros --------------------------------------------------------------------------------------


def test_missing_column_is_named_in_the_error():
    orders = make_orders(THREE_ORDERS).drop(columns=["atraso"])
    with pytest.raises(ValueError, match="atraso"):
        aggregate_orders(orders)


def test_delivery_date_must_already_be_a_date():
    orders = make_orders(THREE_ORDERS)
    orders["data_entrega"] = orders["data_entrega"].dt.strftime("%Y-%m-%d")
    with pytest.raises(ValueError, match="data_entrega"):
        aggregate_orders(orders)

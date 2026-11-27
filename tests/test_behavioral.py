"""Testes da base do modelo comportamental. Todos usam clientes e pedidos inventados."""

import pandas as pd
import pytest

from credit_risk.application import APPLICATION_FEATURES
from credit_risk.behavioral import (
    BEHAVIORAL_CATEGORICAL_FEATURES,
    BEHAVIORAL_FEATURES,
    BEHAVIORAL_NUMERIC_FEATURES,
    ORDER_FEATURES,
    behavioral_splits,
    build_behavioral_data,
    load_behavioral_data,
    save_behavioral_data,
)


def make_customers(ids: list[str], targets: list[int]) -> pd.DataFrame:
    n = len(ids)
    return pd.DataFrame(
        {
            "id_cliente": ids,
            "inadimplente": targets,
            "idade_cnpj": ["(150-250]"] * n,
            "segmento_cliente": ["Segmento A"] * n,
            "fonte_cliente": ["Fonte A"] * n,
            "natureza_juridica": ["Empresa A"] * n,
            "serasa_contagem_negativacoes": [0] * n,
            "serasa_contagem_protestos": [0] * n,
            "serasa_socio_tem_negativacao": [0] * n,
            "ifood_contagem_avaliacoes": [None] * n,
            "ifood_faixa_preco": [None] * n,
            "google_maps_avaliacao": [None] * n,
            "google_maps_contagem_avaliacoes": [None] * n,
            "google_maps_tem_website": [None] * n,
        }
    )


def make_orders(rows: list[tuple]) -> pd.DataFrame:
    """Cada linha: (id_pedido, id_cliente, valor, atraso, data_entrega)."""
    frame = pd.DataFrame(
        rows, columns=["id_pedido", "id_cliente", "valor", "atraso", "data_entrega"]
    )
    frame["data_entrega"] = pd.to_datetime(frame["data_entrega"])
    return frame


# Clientes "10", "2" e "7" têm 3, 2 e 1 pedidos; "5" não tem nenhum. Na tabela de pedidos os IDs
# são números (como o pandas leria do CSV), e na de clientes são texto.
CUSTOMERS = make_customers(["7", "10", "5", "2"], [0, 1, 0, 0])
ORDERS = make_orders(
    [
        (1, 10, "100", "0", "2025-01-10"),
        (2, 10, "200", "(0, 10]", "2025-02-10"),  # atraso 5
        (3, 10, "300", "(10, 30]", "2025-03-10"),  # último pedido, atraso 20
        (4, 2, "50", "0", "2025-01-05"),
        (5, 2, "70", "0", "2025-01-20"),  # último pedido
        (6, 7, "90", "0", "2025-01-01"),  # único pedido
    ]
)


def test_population_is_customers_with_two_or_more_orders_in_text_id_order():
    features, target = build_behavioral_data(CUSTOMERS, ORDERS)
    # Ordem textual dos IDs: "10" vem antes de "2". Os clientes "7" (1 pedido) e "5" ficam fora.
    assert len(features) == 2
    assert target.tolist() == [1, 0]
    assert target.index.equals(features.index)


def test_columns_are_application_features_followed_by_order_aggregates():
    features, _ = build_behavioral_data(CUSTOMERS, ORDERS)
    assert features.columns.tolist() == list(BEHAVIORAL_FEATURES)
    assert list(BEHAVIORAL_FEATURES[: len(APPLICATION_FEATURES)]) == list(APPLICATION_FEATURES)
    assert set(BEHAVIORAL_NUMERIC_FEATURES) | set(BEHAVIORAL_CATEGORICAL_FEATURES) == set(
        BEHAVIORAL_FEATURES
    )
    assert features[list(ORDER_FEATURES)].dtypes.eq("float64").all()


def test_last_order_is_excluded_by_default_and_aggregates_match_each_customer():
    features, _ = build_behavioral_data(CUSTOMERS, ORDERS)
    customer_10, customer_2 = features.iloc[0], features.iloc[1]
    assert customer_10["n_pedidos"] == 2
    assert customer_10["valor_max"] == 200
    assert customer_10["atraso_max"] == 5
    assert customer_10["prop_atrasos"] == pytest.approx(0.5)
    assert customer_2["n_pedidos"] == 1
    assert customer_2["valor_medio"] == 50


def test_keeping_the_last_order_changes_aggregates_but_not_the_population():
    excluded, target_excluded = build_behavioral_data(CUSTOMERS, ORDERS)
    kept, target_kept = build_behavioral_data(CUSTOMERS, ORDERS, exclude_last_order=False)
    assert target_kept.equals(target_excluded)
    assert kept["n_pedidos"].tolist() == [3, 2]
    assert kept.iloc[0]["atraso_max"] == 20
    assert excluded.iloc[0]["atraso_max"] == 5


def test_inputs_are_not_modified():
    customers, orders = CUSTOMERS.copy(), ORDERS.copy()
    build_behavioral_data(customers, orders)
    pd.testing.assert_frame_equal(customers, CUSTOMERS)
    pd.testing.assert_frame_equal(orders, ORDERS)


def test_ids_that_never_match_raise_an_error_without_values():
    customers = make_customers(["a", "b"], [0, 1])
    with pytest.raises(ValueError, match="mesmo formato") as error:
        build_behavioral_data(customers, ORDERS)
    assert "10" not in str(error.value)


def test_no_customer_with_enough_orders_raises():
    with pytest.raises(ValueError, match="2 pedidos ou mais"):
        build_behavioral_data(make_customers(["7"], [0]), ORDERS)


def test_splits_are_five_stratified_folds():
    customers = make_customers([str(i) for i in range(20)], [0] * 10 + [1] * 10)
    orders = make_orders(
        [(2 * i + k, i, "100", "0", f"2025-01-0{k + 1}") for i in range(20) for k in range(2)]
    )
    _, target = build_behavioral_data(customers, orders)
    folds = behavioral_splits(target)
    assert len(folds) == 5
    for _, validation in folds:
        assert target.iloc[validation].sum() == 2


def test_save_refuses_a_destination_under_raw(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    monkeypatch.setattr("credit_risk.behavioral.RAW_DIR", raw)

    with pytest.raises(ValueError, match="fora de data/raw/"):
        save_behavioral_data(pd.DataFrame(), pd.Series(dtype=int), raw / "pedidos.csv")

    assert not raw.exists()


def test_load_and_save_round_trip(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    CUSTOMERS.to_csv(raw / "clientes.csv", index=False, encoding="utf-8-sig")
    ORDERS.to_csv(raw / "pedidos.csv", index=False)

    features, target = load_behavioral_data(raw_dir=raw)
    expected, expected_target = build_behavioral_data(CUSTOMERS, ORDERS)
    assert target.tolist() == expected_target.tolist()
    pd.testing.assert_frame_equal(features[list(ORDER_FEATURES)], expected[list(ORDER_FEATURES)])

    path = save_behavioral_data(features, target, tmp_path / "processed" / "behavioral.csv")
    saved = pd.read_csv(path)
    assert saved.columns.tolist() == [*BEHAVIORAL_FEATURES, "inadimplente"]
    assert len(saved) == 2

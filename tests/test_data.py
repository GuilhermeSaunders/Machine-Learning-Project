"""Testes do carregamento dos CSVs. Todos usam arquivos inventados, criados em pasta temporária."""

import hashlib

import pandas as pd
import pytest

from credit_risk.data import (
    CUSTOMER_COLUMNS,
    ORDER_COLUMNS,
    default_rate,
    load_customers,
    load_orders,
)


def customers_csv(rows: list[dict]) -> str:
    """Monta o texto de um CSV de clientes com todas as colunas esperadas (vazias por padrão)."""
    frame = pd.DataFrame(rows).reindex(columns=CUSTOMER_COLUMNS)
    return frame.to_csv(index=False)


def orders_csv(rows: list[dict]) -> str:
    return pd.DataFrame(rows).reindex(columns=ORDER_COLUMNS).to_csv(index=False)


# --- clientes ---------------------------------------------------------------------------------


def test_customers_keep_cnae_as_text_with_leading_zero(tmp_path):
    # Sem dtype=str, o pandas leria 0111301 como o número 111301 e perderia o zero.
    path = tmp_path / "customers.csv"
    path.write_text(
        customers_csv(
            [
                {"id_cliente": 1, "cnae_codigo": "0111301", "inadimplente": 0},
                {"id_cliente": 2, "cnae_codigo": "56.11-2-01", "inadimplente": 1},
            ]
        )
    )
    customers = load_customers(path)
    assert customers["cnae_codigo"].tolist() == ["0111301", "56.11-2-01"]


def test_customers_ids_are_integers_and_interval_columns_stay_as_text(tmp_path):
    path = tmp_path / "customers.csv"
    path.write_text(
        customers_csv([{"id_cliente": 7, "idade_cnpj": "(150-250]", "inadimplente": 0}])
    )
    customers = load_customers(path)
    assert pd.api.types.is_integer_dtype(customers["id_cliente"])
    assert customers.loc[0, "idade_cnpj"] == "(150-250]"


def test_customers_can_read_only_selected_columns_and_keep_text_ids(tmp_path):
    path = tmp_path / "customers.csv"
    path.write_text("id_cliente,inadimplente,uf\n1,0,TESTE\n001,,TESTE\n", encoding="utf-8-sig")

    customers = load_customers(path, columns=("id_cliente", "inadimplente"), as_text=True)

    assert customers.columns.tolist() == ["id_cliente", "inadimplente"]
    assert customers["id_cliente"].tolist() == ["1", "001"]
    assert customers.loc[0, "inadimplente"] == "0"
    assert pd.isna(customers.loc[1, "inadimplente"])


def test_customers_missing_values_stay_missing(tmp_path):
    # Nulo em ifood_* e google_maps_* significa "não está na plataforma": não pode virar 0.
    path = tmp_path / "customers.csv"
    path.write_text(customers_csv([{"id_cliente": 1, "inadimplente": 0}]))
    customers = load_customers(path)
    assert customers["ifood_contagem_avaliacoes"].isna().all()
    assert customers["google_maps_avaliacao"].isna().all()


def test_customers_prefers_english_name_over_portuguese(tmp_path):
    (tmp_path / "customers.csv").write_text(customers_csv([{"id_cliente": 1, "uf": "EN"}]))
    (tmp_path / "clientes.csv").write_text(customers_csv([{"id_cliente": 2, "uf": "PT"}]))
    customers = load_customers(raw_dir=tmp_path)
    assert customers["id_cliente"].tolist() == [1]


def test_customers_falls_back_to_portuguese_name(tmp_path):
    (tmp_path / "clientes.csv").write_text(customers_csv([{"id_cliente": 2, "uf": "PT"}]))
    customers = load_customers(raw_dir=tmp_path)
    assert customers["id_cliente"].tolist() == [2]


def test_customers_missing_file_names_the_files_it_looked_for(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        load_customers(raw_dir=tmp_path)
    message = str(error.value)
    assert "customers.csv" in message
    assert "clientes.csv" in message


def test_customers_missing_column_is_named_in_the_error(tmp_path):
    path = tmp_path / "customers.csv"
    frame = pd.DataFrame([{"id_cliente": 1, "inadimplente": 0}]).reindex(columns=CUSTOMER_COLUMNS)
    frame.drop(columns=["idade_cnpj"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="idade_cnpj"):
        load_customers(path)


def test_customers_repeated_ids_are_rejected_with_a_count_only(tmp_path):
    path = tmp_path / "customers.csv"
    path.write_text(
        customers_csv(
            [
                {"id_cliente": 123456, "inadimplente": 0},
                {"id_cliente": 123456, "inadimplente": 1},
            ]
        )
    )
    with pytest.raises(ValueError, match="1 valores repetidos") as error:
        load_customers(path)
    assert "123456" not in str(error.value)


# --- pedidos ----------------------------------------------------------------------------------


def test_orders_delivery_date_becomes_datetime_and_ranges_stay_as_text(tmp_path):
    path = tmp_path / "orders.csv"
    path.write_text(
        orders_csv(
            [
                {
                    "id_pedido": 1,
                    "id_cliente": 10,
                    "valor": "(100-250]",
                    "atraso": "0",
                    "data_entrega": "2025-03-04",
                },
                {
                    "id_pedido": 2,
                    "id_cliente": 10,
                    "valor": "(250-500]",
                    "atraso": "(0-5]",
                    "data_entrega": "2025-03-20",
                },
            ]
        )
    )
    orders = load_orders(path)
    assert pd.api.types.is_datetime64_any_dtype(orders["data_entrega"])
    assert orders["data_entrega"].iloc[0] == pd.Timestamp("2025-03-04")
    assert orders.loc[1, "valor"] == "(250-500]"


def test_orders_invalid_date_is_rejected_without_showing_the_value(tmp_path):
    path = tmp_path / "orders.csv"
    path.write_text(
        orders_csv(
            [
                {"id_pedido": 1, "id_cliente": 10, "data_entrega": "2025-03-04"},
                {"id_pedido": 2, "id_cliente": 10, "data_entrega": "valor-secreto-xyz"},
            ]
        )
    )
    with pytest.raises(ValueError, match="1 valores de data_entrega inválidos") as error:
        load_orders(path)
    assert "valor-secreto-xyz" not in str(error.value)


def test_orders_missing_delivery_date_is_kept_as_missing_not_rejected(tmp_path):
    path = tmp_path / "orders.csv"
    path.write_text(
        orders_csv(
            [
                {"id_pedido": 1, "id_cliente": 10, "data_entrega": "2025-03-04"},
                {"id_pedido": 2, "id_cliente": 10, "data_entrega": None},
            ]
        )
    )
    orders = load_orders(path)
    assert orders["data_entrega"].isna().tolist() == [False, True]


def test_orders_repeated_order_ids_are_rejected(tmp_path):
    path = tmp_path / "orders.csv"
    path.write_text(
        orders_csv(
            [
                {"id_pedido": 1, "id_cliente": 10, "data_entrega": "2025-03-04"},
                {"id_pedido": 1, "id_cliente": 11, "data_entrega": "2025-03-05"},
            ]
        )
    )
    with pytest.raises(ValueError, match="id_pedido"):
        load_orders(path)


def test_orders_falls_back_to_portuguese_name(tmp_path):
    (tmp_path / "pedidos.csv").write_text(
        orders_csv([{"id_pedido": 1, "id_cliente": 10, "data_entrega": "2025-03-04"}])
    )
    assert len(load_orders(raw_dir=tmp_path)) == 1


def test_orders_missing_column_is_named_in_the_error(tmp_path):
    path = tmp_path / "orders.csv"
    pd.DataFrame([{"id_pedido": 1, "id_cliente": 10}]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="atraso"):
        load_orders(path)


# --- somente leitura --------------------------------------------------------------------------


def test_loading_never_changes_the_original_file(tmp_path):
    path = tmp_path / "customers.csv"
    path.write_text(customers_csv([{"id_cliente": 1, "cnae_codigo": "0111301"}]))
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    load_customers(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


# --- taxa de inadimplência --------------------------------------------------------------------


def test_default_rate_is_the_share_of_defaulters():
    customers = pd.DataFrame({"inadimplente": [0, 0, 0, 1]})
    assert default_rate(customers) == pytest.approx(0.25)


def test_default_rate_ignores_customers_without_a_target():
    customers = pd.DataFrame({"inadimplente": [0.0, 1.0, None, None]})
    assert default_rate(customers) == pytest.approx(0.5)

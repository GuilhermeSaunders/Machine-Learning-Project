"""Base de treino do modelo comportamental (SCRUM-31).

O modelo comportamental avalia clientes **recorrentes**. Ele usa as mesmas variáveis do modelo de
aplicação (`credit_risk.application`) e soma os agregados do histórico de pedidos
(`credit_risk.orders`), uma linha por cliente.

Decisões (ver deliverables/findings/04-orders-exploration.md e 05-prediction-moment.md):

- **População:** clientes com pelo menos `MIN_ORDERS` (2) pedidos no histórico completo. Quem tem
  um pedido só fica sem histórico depois do corte e continua coberto pelo modelo de aplicação.
  A população é a mesma com e sem o corte do último pedido, então as duas versões podem ser
  comparadas nos mesmos folds (análise de sensibilidade das SCRUM-32/33).
- **Vazamento:** por padrão, o último pedido de cada cliente fica fora dos agregados
  (`exclude_last_order=True`), porque ele pode ser o próprio calote.
- **"Cliente ativo nos últimos 30 dias":** os dados não trazem a data da previsão, então não
  filtramos por data. Todo cliente com histórico entra na base.

Para comparar com o modelo de aplicação na mesma população (o histórico melhora a ordenação?),
treine também com `features[list(APPLICATION_FEATURES)]`, nos mesmos folds.

As transformações aqui são fixas por linha. Imputação, codificação e escala ficam no `Pipeline`
de cada modelo, ajustadas só no treino de cada fold. As mensagens de erro trazem só nomes de
colunas e contagens, nunca valores de clientes.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.application import (
    _ID,
    _SOURCE_COLUMNS,
    _TARGET,
    APPLICATION_CATEGORICAL_FEATURES,
    APPLICATION_FEATURES,
    APPLICATION_NUMERIC_FEATURES,
    application_splits,
    build_application_data,
)
from credit_risk.data import CUSTOMERS_FILENAMES, RAW_DIR, ROOT, _find_raw_file, load_orders
from credit_risk.orders import aggregate_orders

MIN_ORDERS = 2
ORDER_FEATURES = (
    "n_pedidos",
    "valor_min",
    "valor_medio",
    "valor_mediano",
    "valor_max",
    "atraso_medio",
    "atraso_max",
    "prop_atrasos",
)
BEHAVIORAL_FEATURES = (*APPLICATION_FEATURES, *ORDER_FEATURES)
BEHAVIORAL_NUMERIC_FEATURES = (*APPLICATION_NUMERIC_FEATURES, *ORDER_FEATURES)
BEHAVIORAL_CATEGORICAL_FEATURES = APPLICATION_CATEGORICAL_FEATURES

PROCESSED_DIR = ROOT / "data" / "processed"


def _normalize_ids(values: pd.Series) -> pd.Series:
    # O mesmo formato de `build_application_data`: texto sem espaços nas pontas. Assim, um
    # id lido como número na tabela de pedidos (123) bate com o lido como texto ("123").
    return values.astype("string").str.strip()


def build_behavioral_data(
    customers: pd.DataFrame, orders: pd.DataFrame, *, exclude_last_order: bool = True
) -> tuple[pd.DataFrame, pd.Series]:
    """Devolve as variáveis do comportamental e o alvo, alinhados e ordenados pelo ID textual.

    As colunas são `BEHAVIORAL_FEATURES`: as dez de aplicação seguidas dos oito agregados de
    pedidos. A ordem das linhas é a de `build_application_data`, então os folds de
    `behavioral_splits` são reproduzíveis. Não altera as tabelas recebidas.
    """
    if _ID not in orders.columns:
        raise ValueError(f"A tabela de pedidos não tem a coluna {_ID}.")
    if _ID not in customers.columns:
        raise ValueError(f"A tabela de clientes não tem a coluna {_ID}.")

    order_ids = _normalize_ids(orders[_ID])
    customer_ids = _normalize_ids(customers[_ID])
    orders_per_customer = order_ids.value_counts()

    if not customer_ids.isin(orders_per_customer.index).any():
        raise ValueError(
            "Nenhum id_cliente da tabela de clientes aparece na de pedidos. Confira se os "
            "identificadores têm o mesmo formato nas duas tabelas."
        )
    eligible = orders_per_customer.index[orders_per_customer >= MIN_ORDERS]
    selected = customers[customer_ids.isin(eligible).to_numpy()]
    if selected.empty:
        raise ValueError(f"Nenhum cliente tem {MIN_ORDERS} pedidos ou mais.")

    features, target = build_application_data(selected)

    # build_application_data ordena as linhas pelo ID textual; os IDs são únicos (ele valida),
    # então ordenar os mesmos IDs reproduz exatamente aquela ordem.
    ordered_ids = np.sort(_normalize_ids(selected[_ID]).to_numpy(dtype=str))
    history = aggregate_orders(
        orders.assign(**{_ID: order_ids}), exclude_last_order=exclude_last_order
    )
    history = history.reindex(ordered_ids).reset_index(drop=True)
    if history["n_pedidos"].isna().any():
        raise ValueError("Há clientes selecionados sem agregados de pedidos.")

    history = history.astype("float64")
    behavioral = pd.concat([features, history[list(ORDER_FEATURES)]], axis=1)
    return behavioral[list(BEHAVIORAL_FEATURES)], target


def behavioral_splits(target: pd.Series) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Folds do comportamental: o mesmo esquema do modelo de aplicação (5 folds, seed 42)."""
    return application_splits(target)


def load_behavioral_data(
    customers_path: str | Path | None = None,
    orders_path: str | Path | None = None,
    *,
    raw_dir: Path = RAW_DIR,
    exclude_last_order: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Lê os CSVs originais (sem alterá-los) e monta a base do comportamental.

    Sem caminhos, procura os arquivos em `raw_dir` (`customers.csv`/`clientes.csv` e
    `orders.csv`/`pedidos.csv`). Os clientes são lidos como texto, como no modelo de aplicação.
    """
    path = (
        Path(customers_path)
        if customers_path is not None
        else _find_raw_file(CUSTOMERS_FILENAMES, raw_dir)
    )
    try:
        customers = pd.read_csv(path, encoding="utf-8-sig", usecols=_SOURCE_COLUMNS, dtype="string")
    except (OSError, ValueError):
        raise ValueError(
            "Não foi possível carregar a tabela de clientes. Confira caminho, formato e colunas."
        ) from None
    orders = load_orders(orders_path, raw_dir=raw_dir)
    return build_behavioral_data(customers, orders, exclude_last_order=exclude_last_order)


def save_behavioral_data(features: pd.DataFrame, target: pd.Series, path: str | Path) -> Path:
    """Grava a base (variáveis + alvo) em CSV. Use só caminhos dentro de `data/processed/`."""
    path = Path(path)
    if path.resolve().is_relative_to(RAW_DIR.resolve()):
        raise ValueError("O destino da base comportamental deve ficar fora de data/raw/.")
    path.parent.mkdir(parents=True, exist_ok=True)
    features.assign(**{_TARGET: target}).to_csv(path, index=False)
    return path


def main() -> None:
    """Gera as duas versões da base em data/processed/ (com e sem o último pedido)."""
    for exclude, name in [(True, "behavioral.csv"), (False, "behavioral_all_orders.csv")]:
        features, target = load_behavioral_data(exclude_last_order=exclude)
        path = save_behavioral_data(features, target, PROCESSED_DIR / name)
        print(f"{path.relative_to(ROOT)}: {len(features)} clientes, {features.shape[1]} variáveis")


if __name__ == "__main__":
    main()

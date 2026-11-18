"""Agregados do histórico de pedidos por cliente (insumo do modelo comportamental).

A tabela de pedidos tem várias linhas por cliente. O modelo precisa de **uma linha por cliente**,
então resumimos o histórico: quantos pedidos, quanto gastou, com que frequência e quanto atrasou.

**Vazamento de dados:** não sabemos se o último pedido de um cliente inadimplente é o próprio
calote (ver deliverables/findings/05-prediction-moment.md). Se for, usá-lo nos agregados
entregaria a resposta ao modelo. Por isso `aggregate_orders` descarta o último pedido de cada
cliente por padrão (`exclude_last_order=True`); quando o professor responder, basta trocar o
argumento.

As mensagens de erro só trazem nomes de colunas, nunca valores de clientes.
"""

import pandas as pd

from credit_risk.features import interval_midpoint

REQUIRED_COLUMNS = ["id_pedido", "id_cliente", "valor", "atraso", "data_entrega"]


def to_number(values: pd.Series) -> pd.Series:
    """Converte `valor` ou `atraso` em número.

    Essas colunas chegam como texto: ou um número puro ("0"), ou uma faixa como "(5, 15]", que
    vira o ponto médio (10). Faixas abertas, como "(30, inf]", viram o limite conhecido (30) para
    manter a ordem entre as faixas. O que não for reconhecido (e os nulos) vira NaN: compare a
    contagem de NaN antes e depois para descobrir formatos que o código não conhece.
    """
    plain = pd.to_numeric(values, errors="coerce")
    return plain.fillna(interval_midpoint(values)).astype("float64")


def aggregate_orders(orders: pd.DataFrame, *, exclude_last_order: bool = True) -> pd.DataFrame:
    """Resume os pedidos de cada cliente em uma linha (índice `id_cliente`).

    Colunas devolvidas:

    - `n_pedidos`: quantos pedidos entraram na conta;
    - `valor_min`, `valor_medio`, `valor_mediano`, `valor_max`: estatísticas do valor dos pedidos;
    - `atraso_medio`, `atraso_max`: atraso em dias (0 = pagou no prazo);
    - `prop_atrasos`: proporção de pedidos com atraso maior que zero (entre 0 e 1). Pedidos sem
      atraso informado ficam de fora do cálculo, em vez de contarem como "em dia".

    O "último pedido" é o de `data_entrega` mais recente; em caso de empate, o de maior
    `id_pedido`. Pedidos sem data são tratados como os mais antigos.

    Com `exclude_last_order=True` (padrão), o último pedido de cada cliente é descartado **antes**
    de agregar. Clientes que só têm um pedido ficam sem histórico e **não aparecem** no resultado:
    quem junta isso à tabela de clientes decide o que fazer com eles (em geral, ficam fora do
    modelo comportamental, que avalia clientes com histórico).

    Não altera a tabela recebida. Exige `data_entrega` já convertida em data (`load_orders`
    faz isso).
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in orders.columns]
    if missing:
        raise ValueError(f"A tabela de pedidos não tem as colunas: {', '.join(missing)}.")
    if not pd.api.types.is_datetime64_any_dtype(orders["data_entrega"]):
        raise ValueError("A coluna data_entrega precisa ser do tipo data (use load_orders).")

    table = orders[REQUIRED_COLUMNS].copy()
    table["valor_num"] = to_number(table["valor"])
    table["atraso_num"] = to_number(table["atraso"])
    # 1.0 = atrasado, 0.0 = no prazo, NaN = atraso desconhecido (a média ignora os NaN).
    table["atrasado"] = (
        table["atraso_num"].gt(0).astype("float64").where(table["atraso_num"].notna())
    )

    table = table.sort_values(["id_cliente", "data_entrega", "id_pedido"], na_position="first")
    if exclude_last_order:
        is_last = table.groupby("id_cliente").cumcount(ascending=False) == 0
        table = table[~is_last]

    return table.groupby("id_cliente").agg(
        n_pedidos=("id_pedido", "size"),
        valor_min=("valor_num", "min"),
        valor_medio=("valor_num", "mean"),
        valor_mediano=("valor_num", "median"),
        valor_max=("valor_num", "max"),
        atraso_medio=("atraso_num", "mean"),
        atraso_max=("atraso_num", "max"),
        prop_atrasos=("atrasado", "mean"),
    )

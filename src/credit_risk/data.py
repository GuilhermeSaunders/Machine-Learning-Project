"""Carregamento dos CSVs originais da Praso (somente leitura).

Este módulo é a "porta de entrada" dos dados: todo notebook e todo módulo de `src/` deve ler os
CSVs por aqui, para que todos trabalhem com a mesma base, com os mesmos tipos. Ele nunca escreve
em `data/raw/` (ver docs/data-handling.md).

As colunas em faixas, como `idade_cnpj` ("(150-250]"), chegam do jeito que estão no CSV. Quem
transforma faixas em números é `credit_risk.features.interval_midpoint`: o carregamento não
inventa nenhuma interpretação dos dados.

As mensagens de erro só trazem nomes de colunas e contagens, nunca valores dos clientes, porque
uma mensagem colada em um chat ou em um relatório não pode expor dados da Praso.
"""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

# Raiz do repositório: este arquivo fica em <raiz>/src/credit_risk/data.py.
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"

# Os CSVs foram baixados com nomes em português; a documentação propõe os nomes em inglês.
# Aceitamos os dois e damos preferência ao nome em inglês.
CUSTOMERS_FILENAMES = ("customers.csv", "clientes.csv")
ORDERS_FILENAMES = ("orders.csv", "pedidos.csv")

# Colunas esperadas, conforme o dicionário de dados (docs/specification/02-data.md).
CUSTOMER_COLUMNS = [
    "id_cliente",
    "uf",
    "municipio",
    "segmento_cliente",
    "natureza_juridica",
    "fonte_cliente",
    "cnae_codigo",
    "capital_social",
    "idade_cnpj",
    "serasa_contagem_negativacoes",
    "serasa_contagem_protestos",
    "serasa_credores",
    "serasa_socio_tem_negativacao",
    "ifood_contagem_avaliacoes",
    "ifood_faixa_preco",
    "google_maps_avaliacao",
    "google_maps_contagem_avaliacoes",
    "google_maps_tem_website",
    "inadimplente",
]
ORDER_COLUMNS = ["id_pedido", "id_cliente", "valor", "atraso", "data_entrega"]


def _find_raw_file(filenames: Sequence[str], raw_dir: Path) -> Path:
    for name in filenames:
        path = raw_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Nenhum destes arquivos foi encontrado em {raw_dir}: {', '.join(filenames)}. "
        "Baixe os CSVs da Praso e coloque-os em data/raw/ (ver docs/data-handling.md)."
    )


def _check_columns(table: pd.DataFrame, required: Sequence[str], name: str) -> None:
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(f"A tabela de {name} não tem as colunas: {', '.join(missing)}.")


def _check_unique(values: pd.Series, column: str, name: str) -> None:
    repeated = int(values.duplicated().sum())
    if repeated:
        raise ValueError(f"A tabela de {name} tem {repeated} valores repetidos em {column}.")


def find_customers_file(raw_dir: Path = RAW_DIR) -> Path:
    """Localiza a base de clientes, dando preferência ao nome em inglês."""
    return _find_raw_file(CUSTOMERS_FILENAMES, raw_dir)


def load_customers(
    path: str | Path | None = None,
    *,
    raw_dir: Path = RAW_DIR,
    columns: Sequence[str] | None = None,
    as_text: bool = False,
) -> pd.DataFrame:
    """Lê a tabela de clientes (aplicação), com o alvo `inadimplente`.

    Sem `path`, procura `customers.csv` e depois `clientes.csv` em `raw_dir`.

    O `cnae_codigo` é lido como texto: se o pandas o tratasse como número, códigos com zero à
    esquerda (como "01.11-3-01") perderiam o zero e deixariam de bater com a hierarquia do CNAE.
    Os demais tipos são os que o pandas infere; faixas como "(150-250]" ficam como texto.

    `columns` permite ler apenas as colunas solicitadas e deve incluir `id_cliente` para
    conferência de duplicatas. `as_text=True` preserva os valores como texto, inclusive zeros
    à esquerda no ID, para reproduzir a ordenação usada pelo modelo de aplicação.

    Levanta `FileNotFoundError` se o arquivo não existe e `ValueError` se faltam colunas ou se
    `id_cliente` se repete (o que duplicaria linhas em qualquer junção com os pedidos).
    """
    if columns is not None and "id_cliente" not in columns:
        raise ValueError("Inclua id_cliente na seleção de colunas da tabela de clientes.")

    csv_path = Path(path) if path is not None else find_customers_file(raw_dir)
    customers = pd.read_csv(
        csv_path,
        encoding="utf-8-sig",
        usecols=columns,
        dtype="string" if as_text else {"cnae_codigo": str},
    )
    if columns is None:
        _check_columns(customers, CUSTOMER_COLUMNS, "clientes")
    _check_unique(customers["id_cliente"], "id_cliente", "clientes")
    return customers


def load_orders(path: str | Path | None = None, *, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Lê a tabela de pedidos (histórico de compras), com `data_entrega` como data.

    Sem `path`, procura `orders.csv` e depois `pedidos.csv` em `raw_dir`.

    A conversão de `data_entrega` é feita com cuidado: o erro padrão do pandas mostra o valor que
    não conseguiu converter, e aqui isso seria um dado de cliente. Por isso convertemos o que dá,
    contamos o que falhou e informamos só a contagem. `valor` e `atraso` ficam como vêm (faixas).

    Levanta `FileNotFoundError` se o arquivo não existe e `ValueError` se faltam colunas, se
    `id_pedido` se repete ou se há datas que não podem ser convertidas.
    """
    csv_path = Path(path) if path is not None else _find_raw_file(ORDERS_FILENAMES, raw_dir)
    orders = pd.read_csv(csv_path)
    _check_columns(orders, ORDER_COLUMNS, "pedidos")
    _check_unique(orders["id_pedido"], "id_pedido", "pedidos")

    dates = pd.to_datetime(orders["data_entrega"], errors="coerce")
    invalid = int((dates.isna() & orders["data_entrega"].notna()).sum())
    if invalid:
        raise ValueError(f"A tabela de pedidos tem {invalid} valores de data_entrega inválidos.")
    orders["data_entrega"] = dates
    return orders


def default_rate(customers: pd.DataFrame) -> float:
    """Taxa geral de inadimplência: a média do alvo (0/1), ignorando clientes sem o alvo.

    Como o alvo é 0 ou 1, a média é a fração de inadimplentes (0,10 = 10%). Ela diz o quanto as
    classes são desbalanceadas, e é a referência de toda comparação por grupo ("clientes com
    protesto ficam inadimplentes mais ou menos que a média?").
    """
    return float(customers["inadimplente"].mean())

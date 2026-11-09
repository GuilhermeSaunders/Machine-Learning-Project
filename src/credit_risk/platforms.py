# Variáveis de presença e faixas de iFood e Google Maps, sem carregar dados ou consultar o alvo.
#
# Nas colunas de plataforma, nulo significa "o estabelecimento não está na plataforma"
# (docs/specification/02-data.md). Por isso o nulo vira informação (presença/"Ausente"),
# e não algo a imputar.

import re
from decimal import Decimal, InvalidOperation

import pandas as pd

from credit_risk.serasa import _INT64_MAX, _normalize_integer, _validate_customer_columns

IFOOD_COLUMNS = ["ifood_contagem_avaliacoes", "ifood_faixa_preco"]
GOOGLE_MAPS_COLUMNS = [
    "google_maps_avaliacao",
    "google_maps_contagem_avaliacoes",
    "google_maps_tem_website",
]
PLATFORM_COLUMNS = [*IFOOD_COLUMNS, *GOOGLE_MAPS_COLUMNS]

# Cortes fixados antes de olhar o alvo: não ajuste para destacar uma diferença favorável.
# Notas: [0; 3,5), [3,5; 4,2), [4,2; 4,6), [4,6; 5]. Contagens: 0, 1–9, 10–49, 50–199, 200+.
RATING_EDGES = (3.5, 4.2, 4.6)
RATING_LABELS = ["<3,5", "3,5–4,2", "4,2–4,6", "≥4,6", "Ausente", "Inválido"]
COUNT_EDGES = (1, 10, 50, 200)
COUNT_LABELS = ["0", "1–9", "10–49", "50–199", "200+", "Ausente", "Inválido"]
PRICE_LABELS = ["$", "$$", "$$$", "$$$$", "Ausente", "Inválido"]
WEBSITE_LABELS = ["Não", "Sim", "Ausente", "Inválido"]

_PRICE_PATTERN = re.compile(r"\${1,4}")
# Intervalos como "(0, 5]" ou "(150-250]": limites numéricos, separados por vírgula ou hífen.
_NUMBER = r"\d+(?:[.,]\d+)?"
_INTERVAL_PATTERN = re.compile(rf"[(\[]\s*({_NUMBER})\s*[,;-]\s*({_NUMBER})\s*[)\]]")


def _interval_midpoint(value: object) -> tuple[float, float] | None:
    # Devolve (ponto médio, limite superior) ou None se não for um intervalo bem formado.
    if not isinstance(value, str):
        return None
    match = _INTERVAL_PATTERN.fullmatch(value.strip())
    if match is None:
        return None
    low, high = (float(group.replace(",", ".")) for group in match.groups())
    if low > high:
        return None
    return (low + high) / 2, high


def _is_null(value: object) -> bool:
    return bool(pd.isna(value)) if pd.api.types.is_scalar(value) else False


def build_platform_presence(customers: pd.DataFrame) -> pd.DataFrame:
    """Cria ``esta_no_ifood`` e ``esta_no_google_maps`` (Int8: 1 está, 0 não está).

    O cliente está em uma plataforma quando **alguma** coluna dela é não nula; só
    está fora quando todas são nulas. Não consulta o alvo, preserva índice e ordem
    e não altera a entrada. Ter nota ou site igual a zero não equivale a estar fora:
    ``google_maps_tem_website == 0`` com nota preenchida é presença no Google Maps.
    """
    _validate_customer_columns(customers, PLATFORM_COLUMNS)
    presence = pd.DataFrame(index=customers.index.copy())
    for name, columns in (
        ("esta_no_ifood", IFOOD_COLUMNS),
        ("esta_no_google_maps", GOOGLE_MAPS_COLUMNS),
    ):
        present = customers[columns].notna().any(axis=1)
        presence[name] = pd.array(present.astype("int8"), dtype="Int8")
    return presence


def _categorical(labels: list[str], values: list[str]) -> pd.Categorical:
    return pd.Categorical(values, categories=labels, ordered=True)


def _band(value: float, edges: tuple[float, ...], labels: list[str]) -> str:
    # Faixa semiaberta [corte anterior, próximo corte): o valor no corte vai para a faixa de cima.
    position = sum(value >= edge for edge in edges)
    return labels[position]


def _parse_count(value: object) -> tuple[float | None, str]:
    # Intervalo vira ponto médio (pode ser fracionário); valor isolado precisa ser inteiro.
    interval = _interval_midpoint(value)
    if interval is not None:
        return interval[0], "valid"
    number, status = _normalize_integer(value, maximum=_INT64_MAX)
    return number, status


def _parse_rating(value: object) -> tuple[float | None, str]:
    if _is_null(value):
        return None, "missing"
    if isinstance(value, bool):
        return None, "invalid"
    interval = _interval_midpoint(value)
    if interval is not None:
        midpoint, high = interval
        return (midpoint, "valid") if high <= 5 else (None, "invalid")
    try:
        number = Decimal(str(value).strip().replace(",", "."))
    except InvalidOperation:
        return None, "invalid"
    if not number.is_finite() or number < 0 or number > 5:
        return None, "invalid"
    return float(number), "valid"


def build_platform_bands(customers: pd.DataFrame) -> pd.DataFrame:
    """Agrupa as variáveis de plataforma em faixas fixas (Categorical ordenado).

    Colunas devolvidas, com os rótulos definidos neste módulo:
    ``ifood_preco_faixa``, ``ifood_avaliacoes_faixa``, ``google_maps_nota_faixa``,
    ``google_maps_avaliacoes_faixa`` e ``google_maps_website_grupo``.

    Nulo real vira "Ausente" (cliente fora da plataforma) e valor fora do formato
    esperado vira "Inválido": nota fora de [0, 5], contagem negativa ou
    fracionária, preço fora de ``$``..``$$$$`` e site diferente de 0/1. Nada é
    imputado nem descartado. Nota e contagens podem vir como intervalos, como
    ``(0, 5]`` ou ``(150-250]``: o intervalo é convertido para o **ponto médio**
    antes de entrar na faixa. Isso é uma aproximação: o valor real está em algum
    ponto do intervalo. Na nota, um intervalo cujo limite superior passa de 5 é
    "Inválido". Os cortes são fixos, para que nenhum limite seja aprendido do
    conjunto inteiro.
    """
    _validate_customer_columns(customers, PLATFORM_COLUMNS)

    def counts(column: str) -> pd.Categorical:
        labels = []
        for value in customers[column]:
            number, status = _parse_count(value)
            if status != "valid":
                labels.append("Ausente" if status == "missing" else "Inválido")
            else:
                labels.append(_band(number, COUNT_EDGES, COUNT_LABELS))
        return _categorical(COUNT_LABELS, labels)

    prices = []
    for value in customers["ifood_faixa_preco"]:
        if _is_null(value):
            prices.append("Ausente")
        else:
            text = str(value).strip()
            prices.append(text if _PRICE_PATTERN.fullmatch(text) else "Inválido")

    ratings = []
    for value in customers["google_maps_avaliacao"]:
        number, status = _parse_rating(value)
        if status != "valid":
            ratings.append("Ausente" if status == "missing" else "Inválido")
        else:
            ratings.append(_band(number, RATING_EDGES, RATING_LABELS))

    websites = []
    for value in customers["google_maps_tem_website"]:
        number, status = _normalize_integer(value, maximum=1, allow_boolean=True)
        if status != "valid":
            websites.append("Ausente" if status == "missing" else "Inválido")
        else:
            websites.append("Sim" if number == 1 else "Não")

    return pd.DataFrame(
        {
            "ifood_preco_faixa": _categorical(PRICE_LABELS, prices),
            "ifood_avaliacoes_faixa": counts("ifood_contagem_avaliacoes"),
            "google_maps_nota_faixa": _categorical(RATING_LABELS, ratings),
            "google_maps_avaliacoes_faixa": counts("google_maps_contagem_avaliacoes"),
            "google_maps_website_grupo": _categorical(WEBSITE_LABELS, websites),
        },
        index=customers.index.copy(),
    )

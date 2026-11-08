"""Resumos exploratórios de iFood e Google Maps por cliente, sem carregar ou exportar dados."""

from numbers import Integral

import numpy as np
import pandas as pd

from credit_risk.platforms import (
    COUNT_LABELS,
    PLATFORM_COLUMNS,
    PRICE_LABELS,
    RATING_LABELS,
    WEBSITE_LABELS,
    build_platform_bands,
    build_platform_presence,
)
from credit_risk.serasa import _normalize_integer, _validate_customer_columns
from credit_risk.serasa_analysis import _summarize_groups, _validate_identifiers

_PRESENCE_LABELS = ["Não", "Sim"]

# (chave da tabela, coluna das faixas, rótulos na ordem de exibição)
_BAND_TABLES = [
    ("ifood_price_band", "ifood_preco_faixa", PRICE_LABELS),
    ("ifood_review_count_band", "ifood_avaliacoes_faixa", COUNT_LABELS),
    ("google_maps_rating_band", "google_maps_nota_faixa", RATING_LABELS),
    ("google_maps_review_count_band", "google_maps_avaliacoes_faixa", COUNT_LABELS),
    ("google_maps_website", "google_maps_website_grupo", WEBSITE_LABELS),
]


def summarize_platforms(
    customers: pd.DataFrame, *, min_group_size: int = 30
) -> dict[str, pd.DataFrame]:
    """Retorna taxas de inadimplência agregadas por presença e por faixa, sem alterar a entrada.

    Exige ``id_cliente`` único e não nulo, ``inadimplente`` e as cinco colunas de
    plataforma. Tabelas devolvidas (cada uma com o formato de ``summarize_serasa``):

    - ``overview``: referência geral;
    - ``ifood_presence`` e ``google_maps_presence``: quem está × quem não está;
    - ``ifood_price_band``, ``ifood_review_count_band``, ``google_maps_rating_band``,
      ``google_maps_review_count_band`` e ``google_maps_website``: faixas fixas, com
      os grupos "Ausente" (fora da plataforma) e "Inválido" separados.

    Alvo nulo ou inválido fica fora do denominador das taxas e é contado à parte.
    A referência geral usa todos os clientes com alvo válido. ``min_group_size``
    apenas sinaliza suporte pequeno (``small_group``), sem excluir grupos.
    A comparação é descritiva: não demonstra causalidade nem poder preditivo.
    """
    _validate_customer_columns(customers, ["id_cliente", "inadimplente", *PLATFORM_COLUMNS])
    if isinstance(min_group_size, bool) or not isinstance(min_group_size, Integral):
        raise TypeError("O suporte mínimo deve ser um inteiro positivo.")
    if min_group_size < 1:
        raise ValueError("O suporte mínimo deve ser um inteiro positivo.")
    _validate_identifiers(customers["id_cliente"])

    targets = [
        _normalize_integer(value, maximum=1, allow_boolean=True)
        for value in customers["inadimplente"]
    ]
    valid_targets = [value for value, status in targets if status == "valid"]
    baseline = sum(valid_targets) / len(valid_targets) if valid_targets else np.nan

    def summarize(groups, labels):
        return _summarize_groups(groups, labels, targets, baseline, min_group_size)

    presence = build_platform_presence(customers)
    bands = build_platform_bands(customers)

    tables = {"overview": summarize(["Todos"] * len(customers), ["Todos"])}
    for key, column in (
        ("ifood_presence", "esta_no_ifood"),
        ("google_maps_presence", "esta_no_google_maps"),
    ):
        groups = ["Sim" if value == 1 else "Não" for value in presence[column]]
        tables[key] = summarize(groups, _PRESENCE_LABELS)
    for key, column, labels in _BAND_TABLES:
        tables[key] = summarize(bands[column].astype(str).tolist(), labels)
    return tables

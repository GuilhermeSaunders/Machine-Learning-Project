from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from credit_risk.platforms import (
    PLATFORM_COLUMNS,
    _interval_midpoint,
    build_platform_bands,
    build_platform_presence,
)
from credit_risk.serasa import (
    _normalize_integer,
    _validate_customer_columns,
    build_serasa_count_features,
)
from credit_risk.serasa_analysis import _validate_identifiers

_ID = "id_cliente"
_TARGET = "inadimplente"
_REGISTRATION_COLUMNS = ("idade_cnpj", "segmento_cliente", "fonte_cliente", "natureza_juridica")
_SERASA_COLUMNS = (
    "serasa_tem_negativacao",
    "serasa_contagem_negativacoes",
    "serasa_socio_tem_negativacao",
)
_PRESENCE_COLUMNS = ("esta_no_ifood", "esta_no_google_maps")
_MAPS_BAND = "google_maps_avaliacoes_faixa"
_SOURCE_COLUMNS = (
    _ID,
    _TARGET,
    *_REGISTRATION_COLUMNS,
    *_SERASA_COLUMNS[1:],
    "serasa_contagem_protestos",  # Exigida pelo tratamento Serasa, fora das entradas do modelo.
    *PLATFORM_COLUMNS,
)

APPLICATION_FEATURES = (*_REGISTRATION_COLUMNS, *_SERASA_COLUMNS, *_PRESENCE_COLUMNS, _MAPS_BAND)
APPLICATION_CATEGORICAL_FEATURES = (*_REGISTRATION_COLUMNS[1:], _MAPS_BAND)
APPLICATION_NUMERIC_FEATURES = (
    _REGISTRATION_COLUMNS[0],
    *_SERASA_COLUMNS,
    *_PRESENCE_COLUMNS,
)
APPLICATION_N_SPLITS = 5
APPLICATION_RANDOM_STATE = 42


def _age_midpoint(value: object) -> float:
    interval = _interval_midpoint(value)
    return interval[0] if interval is not None else np.nan


def build_application_data(customers: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Devolve as dez features e o alvo, alinhados e ordenados pelo ID textual.

    O ID serve apenas para fixar a ordem entre execuções. As transformações são
    fixas por linha. Imputação, codificação e agrupamento de categorias devem
    ser ajustados no Pipeline de cada modelo, só no treino de cada fold.
    """
    _validate_customer_columns(customers, _SOURCE_COLUMNS)
    identifiers = customers[_ID].astype("string").str.strip().replace("", pd.NA)
    _validate_identifiers(identifiers)
    ordered = customers.iloc[identifiers.argsort(kind="stable").to_numpy()].reset_index(drop=True)

    targets = [
        _normalize_integer(value, maximum=1, allow_boolean=True)[0] for value in ordered[_TARGET]
    ]
    if any(value is None for value in targets):
        raise ValueError("inadimplente deve conter apenas 0 e 1, sem valores ausentes.")
    target = pd.Series(targets, index=ordered.index, name=_TARGET, dtype="int8")

    registration = ordered[list(_REGISTRATION_COLUMNS)].copy()
    registration["idade_cnpj"] = registration["idade_cnpj"].map(_age_midpoint)
    serasa = build_serasa_count_features(ordered)[list(_SERASA_COLUMNS)]
    presence = build_platform_presence(ordered)[list(_PRESENCE_COLUMNS)]
    maps_band = build_platform_bands(ordered)[[_MAPS_BAND]]

    features = pd.concat([registration, serasa, presence, maps_band], axis=1)
    dtypes = {
        **dict.fromkeys(APPLICATION_NUMERIC_FEATURES, "float64"),
        **dict.fromkeys(APPLICATION_CATEGORICAL_FEATURES, "str"),
    }
    return features.astype(dtypes), target


def load_application_data(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Carrega apenas as colunas necessárias do CSV original, sem alterá-lo."""
    try:
        customers = pd.read_csv(path, encoding="utf-8-sig", usecols=_SOURCE_COLUMNS, dtype="string")
    except (OSError, ValueError):
        raise ValueError(
            "Não foi possível carregar a base de aplicação. Confira caminho, formato e colunas."
        ) from None
    return build_application_data(customers)


def application_splits(target: pd.Series) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Gera os pares de posições de treino/validação para a base ordenada."""
    if not target.isin((0, 1)).all():
        raise ValueError("A validação espera um alvo binário sem valores ausentes.")
    class_counts = target.value_counts().reindex([0, 1], fill_value=0)
    if class_counts.min() < APPLICATION_N_SPLITS:
        raise ValueError("Cada classe precisa de pelo menos cinco exemplos para os cinco folds.")

    splitter = StratifiedKFold(
        n_splits=APPLICATION_N_SPLITS, shuffle=True, random_state=APPLICATION_RANDOM_STATE
    )
    return tuple(splitter.split(np.zeros(len(target)), target))

# Tratamento das contagens e indicadores Serasa, sem carregar dados ou consultar o alvo.

from decimal import Decimal, InvalidOperation
from numbers import Integral, Real

import numpy as np
import pandas as pd

_COUNT_INDICATORS = {
    "serasa_contagem_negativacoes": "serasa_tem_negativacao",
    "serasa_contagem_protestos": "serasa_tem_protesto",
}
_PARTNER_COLUMN = "serasa_socio_tem_negativacao"
_INT64_MAX = 2**63 - 1


def _normalize_integer(
    value: object, *, maximum: int, allow_boolean: bool = False
) -> tuple[int | None, str]:
    # Distingue ausência de formato inválido sem incluir valores em diagnósticos.

    if value is None or value is pd.NA or value is pd.NaT:
        return None, "missing"

    if isinstance(value, (bool, np.bool_)):
        return (int(value), "valid") if allow_boolean else (None, "invalid")

    if not isinstance(value, (str, Integral, Real, Decimal)):
        return None, "invalid"

    try:
        number = Decimal(str(value).strip())
    except InvalidOperation:
        return None, "invalid"

    # NaN numérico é ausência; o texto literal "NaN" não substitui um nulo real.
    if number.is_nan():
        return None, "invalid" if isinstance(value, str) else "missing"
    if not number.is_finite() or number < 0 or number > maximum:
        return None, "invalid"
    if number != number.to_integral_value():
        return None, "invalid"
    return int(number), "valid"


def build_serasa_count_features(customers: pd.DataFrame) -> pd.DataFrame:
    """Retorna oito colunas normalizadas, preservando índice, ordem e entrada.

    Exige as duas contagens Serasa e ``serasa_socio_tem_negativacao``; outras
    colunas são ignoradas. Não exige credores, identificador ou alvo.

    Contagens exatas, entre zero e o máximo de Int64, aceitam números e strings
    numéricas (inclusive "2.0"). Booleanos não são contagens. Sócio aceita 0/1,
    suas representações numéricas equivalentes e booleanos. Strings "True" e
    "False" não são convertidas por veracidade.

    As contagens usam Int64 e os três indicadores usam Int8, ambos anuláveis.
    Cada coluna original recebe uma coluna ``<nome>_status`` com ``valid``,
    ``missing`` ou ``invalid``. Ausentes e inválidos resultam em NA no valor
    normalizado e no indicador de presença, permitindo distinguir os dois casos
    pelo status. Zero permanece zero e presença é um somente para contagem positiva.

    Strings vazias, intervalos, frações, infinitos e formatos não suportados são
    inválidos. Intervalos exigem um tratamento explícito futuro; não são convertidos
    em contagens exatas por ponto médio. Nenhuma linha é descartada ou imputada.
    Os status são diagnósticos; sua utilização no modelo deve ser decidida depois.
    """
    if not isinstance(customers, pd.DataFrame):
        raise TypeError("A entrada deve ser um DataFrame de clientes.")
    if not customers.columns.is_unique:
        raise ValueError("As colunas de entrada devem ter nomes únicos.")

    required = [*_COUNT_INDICATORS, _PARTNER_COLUMN]
    missing = [column for column in required if column not in customers.columns]
    if missing:
        raise ValueError("Colunas obrigatórias ausentes: " + ", ".join(missing))

    features = pd.DataFrame(index=customers.index.copy())
    for column, indicator in _COUNT_INDICATORS.items():
        normalized = [_normalize_integer(value, maximum=_INT64_MAX) for value in customers[column]]
        values = [value for value, _ in normalized]
        features[column] = pd.array(values, dtype="Int64")
        features[f"{column}_status"] = pd.array(
            [status for _, status in normalized], dtype="string"
        )
        features[indicator] = pd.array(
            [None if value is None else int(value > 0) for value in values], dtype="Int8"
        )

    partners = [
        _normalize_integer(value, maximum=1, allow_boolean=True)
        for value in customers[_PARTNER_COLUMN]
    ]
    features[_PARTNER_COLUMN] = pd.array([value for value, _ in partners], dtype="Int8")
    features[f"{_PARTNER_COLUMN}_status"] = pd.array(
        [status for _, status in partners], dtype="string"
    )
    return features

# Tratamento das contagens e indicadores Serasa, sem carregar dados ou consultar o alvo.

from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from numbers import Integral, Real

import numpy as np
import pandas as pd

_COUNT_INDICATORS = {
    "serasa_contagem_negativacoes": "serasa_tem_negativacao",
    "serasa_contagem_protestos": "serasa_tem_protesto",
}
_PARTNER_COLUMN = "serasa_socio_tem_negativacao"
_CREDITORS_COLUMN = "serasa_credores"
_INT64_MAX = 2**63 - 1


def _validate_customer_columns(customers: pd.DataFrame, required: Sequence[str]) -> None:
    # As mensagens usam somente nomes de colunas esperados, nunca valores de clientes.
    if not isinstance(customers, pd.DataFrame):
        raise TypeError("A entrada deve ser um DataFrame de clientes.")
    if not customers.columns.is_unique:
        raise ValueError("As colunas de entrada devem ter nomes únicos.")
    missing = [column for column in required if column not in customers.columns]
    if missing:
        raise ValueError("Colunas obrigatórias ausentes: " + ", ".join(missing))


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
    _validate_customer_columns(customers, [*_COUNT_INDICATORS, _PARTNER_COLUMN])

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


def _parse_creditors(value: object) -> tuple[tuple[str, ...] | None, str]:
    # Nulo nesta coluna significa ausência de dívida, conforme o dicionário da Praso.
    if value is None or value is pd.NA or value is pd.NaT:
        return (), "missing"
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return (), "missing"
    if isinstance(value, Decimal) and value.is_nan():
        return (), "missing"
    if not isinstance(value, str):
        return None, "invalid"

    segments = tuple(segment.strip() for segment in value.split(","))
    if len(segments) > 5 or not all(segments):
        return None, "invalid"
    return segments, "valid"


def get_serasa_creditor_segments(customers: pd.DataFrame) -> tuple[str, ...]:
    """Lista segmentos únicos em ordem alfabética, ignorando listas inválidas.

    Remove espaços nas extremidades, preservando maiúsculas e acentos. Exige
    somente ``serasa_credores`` e não consulta o alvo. Na modelagem, chamar apenas
    no treino de cada divisão/fold; reutilizar a lista na validação e no teste.
    Na exploração, a lista serve para escolher os segmentos analisados localmente.
    """
    _validate_customer_columns(customers, [_CREDITORS_COLUMN])
    vocabulary = set()
    for value in customers[_CREDITORS_COLUMN]:
        segments, _ = _parse_creditors(value)
        if segments is not None:
            vocabulary.update(segments)
    return tuple(sorted(vocabulary))


def _validate_creditor_segments(segments: Sequence[str]) -> tuple[str, ...]:
    # Não incluir o conteúdo do vocabulário em erros, pois pode vir de dados reais.
    if isinstance(segments, str) or not isinstance(segments, Sequence):
        raise TypeError("Os segmentos devem ser uma sequência ordenada de textos.")
    if any(not isinstance(segment, str) for segment in segments):
        raise ValueError("Cada segmento deve ser um texto não vazio e sem vírgulas.")
    normalized = tuple(segment.strip() for segment in segments)
    if any(not segment or "," in segment for segment in normalized):
        raise ValueError("Cada segmento deve ser um texto não vazio e sem vírgulas.")
    if len(set(normalized)) != len(normalized):
        raise ValueError("Os segmentos devem ser únicos após remover espaços nas extremidades.")
    return normalized


def build_serasa_creditor_features(
    customers: pd.DataFrame, *, segments: Sequence[str]
) -> pd.DataFrame:
    """Cria contagens observadas e presença por segmento sem alterar os clientes.

    Exige somente ``serasa_credores``, com listas textuais separadas por vírgulas.
    Repetições representam credores diferentes do mesmo segmento: "A, A, B" tem
    três credores observados e dois segmentos distintos. A lista mostra até cinco
    credores recentes; as contagens não representam necessariamente o total real.

    Retorna ``serasa_credores_observados``, ``serasa_segmentos_distintos`` (Int64),
    ``serasa_credores_status`` (valid/missing/invalid),
    ``serasa_tem_segmento_desconhecido`` (Int8) e uma coluna Int8
    ``serasa_segmento_<segmento>`` por item de ``segments``, na ordem fornecida.
    Mantém maiúsculas e acentos; remove somente espaços nas extremidades.

    ``segments`` é obrigatório para manter o esquema estável entre conjuntos.
    Segmentos fora desse vocabulário ativam o indicador de desconhecido, sem
    alterar as contagens observadas nem criar colunas. Um vocabulário vazio é
    permitido: todo segmento presente será desconhecido. Na modelagem, obtenha
    o vocabulário somente no treino com ``get_serasa_creditor_segments``.

    Nulos reais recebem status missing e contagens/indicadores zero, conforme
    o dicionário. Strings vazias, itens vazios, tipos incompatíveis e mais de
    cinco entradas invalidam a lista inteira: status invalid e valores NA.
    Não há truncamento, descarte de linhas ou consulta ao alvo. Índice e ordem
    são preservados; as colunas de status são diagnósticos para análise posterior.
    """
    _validate_customer_columns(customers, [_CREDITORS_COLUMN])
    vocabulary = _validate_creditor_segments(segments)
    known_segments = set(vocabulary)
    parsed = [_parse_creditors(value) for value in customers[_CREDITORS_COLUMN]]
    features = pd.DataFrame(index=customers.index.copy())
    features["serasa_credores_observados"] = pd.array(
        [None if items is None else len(items) for items, _ in parsed], dtype="Int64"
    )
    distinct = [None if items is None else set(items) for items, _ in parsed]
    features["serasa_segmentos_distintos"] = pd.array(
        [None if items is None else len(items) for items in distinct], dtype="Int64"
    )
    features["serasa_credores_status"] = pd.array([status for _, status in parsed], dtype="string")
    features["serasa_tem_segmento_desconhecido"] = pd.array(
        [None if items is None else int(bool(items - known_segments)) for items in distinct],
        dtype="Int8",
    )
    for segment in vocabulary:
        features[f"serasa_segmento_{segment}"] = pd.array(
            [None if items is None else int(segment in items) for items in distinct], dtype="Int8"
        )
    return features

"""Resumos exploratórios Serasa por cliente, sem carregar ou exportar dados."""

from collections.abc import Sequence
from numbers import Integral

import numpy as np
import pandas as pd

from credit_risk.serasa import (
    _normalize_integer,
    _validate_customer_columns,
    build_serasa_count_features,
    build_serasa_creditor_features,
    get_serasa_creditor_segments,
)

_COUNTS = {
    "serasa_contagem_negativacoes": ("negativation", "serasa_tem_negativacao"),
    "serasa_contagem_protestos": ("protest", "serasa_tem_protesto"),
}
_PARTNER = "serasa_socio_tem_negativacao"
_BINARY_LABELS = ["Não", "Sim", "Ausente", "Inválido"]
_BAND_LABELS = ["0", "1", "2–4", "5+", "Ausente", "Inválido"]
_EXACT_LABELS = [str(value) for value in range(6)] + ["Inválido"]


def _validate_identifiers(identifiers: pd.Series) -> None:
    # Compartilhada com platforms_analysis: um cliente por linha, sem identificadores inválidos.
    if not identifiers.map(pd.api.types.is_scalar).all():
        raise ValueError("id_cliente deve conter identificadores escalares.")
    if identifiers.isna().any():
        raise ValueError("id_cliente não pode conter valores ausentes.")
    if identifiers.duplicated().any():
        raise ValueError("id_cliente deve ser único; resolva as duplicatas antes da análise.")


def _group_labels(values, statuses, *, binary=False, exact=False, missing_is_zero=False):
    labels = []
    for value, status in zip(values, statuses, strict=True):
        if status == "invalid":
            labels.append("Inválido")
        elif status == "missing" and not missing_is_zero:
            labels.append("Ausente")
        elif binary:
            labels.append("Sim" if value == 1 else "Não")
        elif exact or value < 2:
            labels.append(str(value))
        else:
            labels.append("2–4" if value < 5 else "5+")
    return labels


def _summarize_groups(groups, labels, targets, baseline_rate, min_group_size):
    # Construção posicional evita multiplicar clientes quando o índice original se repete.
    target_values = [value for value, _ in targets]
    target_status = [status for _, status in targets]
    frame = pd.DataFrame(
        {
            "group": pd.Categorical(groups, categories=labels, ordered=True),
            "valid_targets": [int(status == "valid") for status in target_status],
            "missing_targets": [int(status == "missing") for status in target_status],
            "invalid_targets": [int(status == "invalid") for status in target_status],
            "defaults": [0 if value is None else value for value in target_values],
        }
    )
    summary = frame.groupby("group", observed=False).agg(
        customers=("group", "size"),
        valid_targets=("valid_targets", "sum"),
        missing_targets=("missing_targets", "sum"),
        invalid_targets=("invalid_targets", "sum"),
        defaults=("defaults", "sum"),
    )
    summary.index = pd.Index(labels, name="group")
    summary["default_rate"] = summary["defaults"] / summary["valid_targets"].replace(0, np.nan)
    summary["baseline_rate"] = baseline_rate
    summary["difference_pp"] = 100 * (summary["default_rate"] - baseline_rate)
    summary["small_group"] = summary["valid_targets"] < min_group_size
    return summary


def summarize_serasa(
    customers: pd.DataFrame,
    *,
    creditor_segments: Sequence[str] | None = None,
    min_group_size: int = 30,
) -> dict[str, pd.DataFrame]:
    """Retorna diagnóstico e taxas agregadas, sem modificar a tabela de clientes.

    Exige id_cliente único e não nulo, inadimplente e as quatro colunas Serasa.
    Não remove duplicatas arbitrariamente e não usa o índice como identificador.
    O alvo aceita 0/1, booleanos e representações numéricas equivalentes; nulos e
    inválidos ficam fora do denominador das taxas e são contados separadamente.

    A referência geral usa todos os clientes com alvo válido da entrada. Taxas
    sem alvo válido são NaN; difference_pp mede a diferença em pontos percentuais
    para essa mesma referência. Os resumos mantêm categorias vazias e grupos de
    variáveis ausentes/inválidas. Credores nulos entram em zero conforme o dicionário.

    min_group_size sinaliza suporte pequeno, sem excluir clientes ou grupos.
    creditor_segments=None descobre os segmentos para exploração local; na
    modelagem, a escolha do vocabulário deve usar somente treino de cada fold.
    O resumo creditor_segments tem índice (segment, group) e compara presença
    com ausência; um cliente conta uma vez por segmento, mesmo com credores repetidos.
    Grupos de segmentos diferentes se sobrepõem e não devem ser somados.
    """
    _validate_customer_columns(
        customers, ["id_cliente", "inadimplente", *_COUNTS, _PARTNER, "serasa_credores"]
    )
    if isinstance(min_group_size, bool) or not isinstance(min_group_size, Integral):
        raise TypeError("O suporte mínimo deve ser um inteiro positivo.")
    if min_group_size < 1:
        raise ValueError("O suporte mínimo deve ser um inteiro positivo.")
    _validate_identifiers(customers["id_cliente"])

    counts = build_serasa_count_features(customers)
    segments = (
        get_serasa_creditor_segments(customers) if creditor_segments is None else creditor_segments
    )
    creditors = build_serasa_creditor_features(customers, segments=segments)
    targets = [
        _normalize_integer(value, maximum=1, allow_boolean=True)
        for value in customers["inadimplente"]
    ]
    valid_targets = [value for value, status in targets if status == "valid"]
    baseline = sum(valid_targets) / len(valid_targets) if valid_targets else np.nan

    def summarize(groups, labels):
        return _summarize_groups(groups, labels, targets, baseline, min_group_size)

    tables = {"overview": summarize(["Todos"] * len(customers), ["Todos"])}
    statuses = {"inadimplente": [status for _, status in targets]}
    for column, (prefix, indicator) in _COUNTS.items():
        status = counts[f"{column}_status"].tolist()
        statuses[column] = status
        tables[f"{prefix}_presence"] = summarize(
            _group_labels(counts[indicator], status, binary=True), _BINARY_LABELS
        )
        tables[f"{prefix}_count"] = summarize(_group_labels(counts[column], status), _BAND_LABELS)
    statuses[_PARTNER] = counts[f"{_PARTNER}_status"].tolist()
    tables["partner_negativation"] = summarize(
        _group_labels(counts[_PARTNER], statuses[_PARTNER], binary=True), _BINARY_LABELS
    )
    creditor_status = creditors["serasa_credores_status"].tolist()
    statuses["serasa_credores"] = creditor_status
    tables["creditor_unknown_segment"] = summarize(
        _group_labels(
            creditors["serasa_tem_segmento_desconhecido"],
            creditor_status,
            binary=True,
            missing_is_zero=True,
        ),
        ["Não", "Sim", "Inválido"],
    )
    for key, column in (
        ("creditor_count", "serasa_credores_observados"),
        ("creditor_segment_count", "serasa_segmentos_distintos"),
    ):
        tables[key] = summarize(
            _group_labels(creditors[column], creditor_status, exact=True, missing_is_zero=True),
            _EXACT_LABELS,
        )

    segment_tables = {}
    for column in creditors:
        if column.startswith("serasa_segmento_"):
            name = column.removeprefix("serasa_segmento_")
            segment_tables[name] = summarize(
                _group_labels(
                    creditors[column], creditor_status, binary=True, missing_is_zero=True
                ),
                ["Não", "Sim", "Inválido"],
            )
    if segment_tables:
        tables["creditor_segments"] = pd.concat(segment_tables, names=["segment", "group"])
    else:
        empty = tables["overview"].iloc[:0].copy()
        empty.index = pd.MultiIndex.from_arrays([[], []], names=["segment", "group"])
        tables["creditor_segments"] = empty

    tables["quality"] = pd.DataFrame(
        {
            column: {
                **{status: values.count(status) for status in ("valid", "missing", "invalid")},
                "total": len(values),
            }
            for column, values in statuses.items()
        }
    ).T.rename_axis("variable")
    return tables

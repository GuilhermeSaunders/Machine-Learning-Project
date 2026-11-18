"""Testes dos pipelines e da validação cruzada. Todos usam dados inventados."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from credit_risk.behavioral import (
    BEHAVIORAL_CATEGORICAL_FEATURES,
    BEHAVIORAL_FEATURES,
    BEHAVIORAL_NUMERIC_FEATURES,
)
from credit_risk.behavioral_models import compare_models
from credit_risk.modeling import MODEL_NAMES, build_pipeline, cross_validate_auc, summarize_auc


def make_frame(n: int = 200, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Base inventada com as colunas do comportamental. Só `atraso_medio` explica o alvo."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({column: rng.normal(size=n) for column in BEHAVIORAL_NUMERIC_FEATURES})
    for column in BEHAVIORAL_CATEGORICAL_FEATURES:
        # Uma categoria comum, uma rara (vai virar "outros") e alguns nulos.
        frame[column] = rng.choice(["comum", "outra", "rara"], size=n, p=[0.6, 0.37, 0.03])
        frame.loc[frame.index[:5], column] = np.nan
    frame.loc[frame.index[5:15], "idade_cnpj"] = np.nan  # nulos numéricos
    target = (frame["atraso_medio"] + rng.normal(scale=0.5, size=n) > 0.5).astype("int8")
    return frame[list(BEHAVIORAL_FEATURES)], pd.Series(target, name="inadimplente")


def folds_for(y: pd.Series):
    return tuple(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_every_model_learns_the_signal_with_nulls_and_rare_categories(model):
    X, y = make_frame()
    pipeline = build_pipeline(model, BEHAVIORAL_NUMERIC_FEATURES, BEHAVIORAL_CATEGORICAL_FEATURES)
    aucs = cross_validate_auc(pipeline, X, y, folds_for(y))
    assert len(aucs) == 5
    assert aucs.mean() > 0.8


def test_unseen_category_in_validation_does_not_break_the_pipeline():
    X, y = make_frame()
    pipeline = build_pipeline(
        "regressao_logistica", BEHAVIORAL_NUMERIC_FEATURES, BEHAVIORAL_CATEGORICAL_FEATURES
    )
    pipeline.fit(X, y)
    new = X.head(3).copy()
    new[BEHAVIORAL_CATEGORICAL_FEATURES[0]] = "nunca_vista"
    assert pipeline.predict_proba(new).shape == (3, 2)


def test_unknown_model_name_raises():
    with pytest.raises(ValueError, match="Modelo desconhecido"):
        build_pipeline("svm", ["a"], [])


def test_summarize_auc_reports_mean_std_and_folds():
    summary = summarize_auc(np.array([0.6, 0.8]))
    assert summary["auc_media"] == pytest.approx(0.7)
    assert summary["auc_desvio"] == pytest.approx(0.1)
    assert summary["auc_fold1"] == pytest.approx(0.6)
    assert summary["auc_fold2"] == pytest.approx(0.8)


def test_compare_models_has_one_row_per_variant_and_history_beats_application():
    X, y = make_frame()
    results = compare_models(X, X, y, models=("regressao_logistica",))
    assert results[["variaveis", "ultimo_pedido"]].values.tolist() == [
        ["aplicacao", "nao_usa"],
        ["comportamental", "fora"],
        ["comportamental", "dentro"],
    ]
    assert {"auc_media", "auc_desvio", "auc_fold5"} <= set(results.columns)
    application, behavioral = results["auc_media"].iloc[0], results["auc_media"].iloc[1]
    assert behavioral > application + 0.2  # o sinal está só no histórico


def test_compare_models_rejects_versions_with_different_customers():
    X, y = make_frame()
    with pytest.raises(ValueError, match="mesmos clientes"):
        compare_models(X, X.iloc[:-1], y)

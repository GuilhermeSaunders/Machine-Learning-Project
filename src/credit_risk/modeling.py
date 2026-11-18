"""Pipelines dos modelos e validação cruzada por ROC-AUC.

Cada modelo é um `Pipeline` do scikit-learn: imputação, agrupamento de categorias raras,
codificação e escala são ajustados **só no treino de cada fold**, o que evita vazamento.

Três algoritmos, do mais simples ao mais flexível:

- `regressao_logistica`: o baseline. Variáveis numéricas imputadas pela mediana (com indicador
  de ausência) e padronizadas; categóricas com as raras agrupadas e codificadas em one-hot.
- `random_forest`: mesmas entradas, sem padronização (árvores não precisam).
- `xgboost`: as numéricas entram com os nulos, que o XGBoost trata sozinho.

Os hiperparâmetros são fixos e conservadores (árvores rasas, folhas com vários clientes),
porque a base é pequena e não há tempo para uma busca de hiperparâmetros sem vazamento.
Serve para os dois modelos, de aplicação e comportamental.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from credit_risk.features import RareCategoryGrouper

RANDOM_STATE = 42
RARE_MIN_COUNT = 30  # categorias com menos clientes que isso, no treino, viram "outros"
MODEL_NAMES = ("regressao_logistica", "random_forest", "xgboost")


def _categorical_steps() -> Pipeline:
    return make_pipeline(
        RareCategoryGrouper(min_count=RARE_MIN_COUNT),
        SimpleImputer(strategy="constant", fill_value="ausente"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )


def _numeric_steps(model_name: str):
    if model_name == "xgboost":
        return "passthrough"  # o XGBoost aprende para que lado mandar os nulos
    steps = [SimpleImputer(strategy="median", add_indicator=True)]
    if model_name == "regressao_logistica":
        steps.append(StandardScaler())  # a regularização da logística depende da escala
    return make_pipeline(*steps)


def _classifier(model_name: str):
    if model_name == "regressao_logistica":
        return LogisticRegression(max_iter=2000)
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=500, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE
        )
    if model_name == "xgboost":
        return XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="auc",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Modelo desconhecido: {model_name}. Use um de: {', '.join(MODEL_NAMES)}.")


def build_pipeline(model_name: str, numeric: Sequence[str], categorical: Sequence[str]) -> Pipeline:
    """Monta o Pipeline completo (pré-processamento + classificador) de um dos `MODEL_NAMES`."""
    classifier = _classifier(model_name)  # valida o nome antes de montar o resto
    preprocess = ColumnTransformer(
        [
            ("numericas", _numeric_steps(model_name), list(numeric)),
            ("categoricas", _categorical_steps(), list(categorical)),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocess", preprocess), ("model", classifier)])


def cross_validate_auc(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """ROC-AUC de cada fold. O Pipeline é reajustado do zero no treino de cada fold."""
    return cross_val_score(pipeline, X, y, cv=list(folds), scoring="roc_auc")


def summarize_auc(aucs: np.ndarray) -> dict[str, float]:
    """Média, desvio e o valor de cada fold, no formato das tabelas de resultados."""
    summary = {"auc_media": float(np.mean(aucs)), "auc_desvio": float(np.std(aucs))}
    summary.update({f"auc_fold{i}": float(auc) for i, auc in enumerate(aucs, start=1)})
    return summary

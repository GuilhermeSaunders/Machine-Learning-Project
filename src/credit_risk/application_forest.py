"""Treina e avalia a Random Forest do modelo de aplicação (SCRUM-30)."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from credit_risk.application import (
    APPLICATION_CATEGORICAL_FEATURES,
    APPLICATION_NUMERIC_FEATURES,
    APPLICATION_RANDOM_STATE,
    evaluate_application_model,
    load_application_data,
)
from credit_risk.modeling import build_pipeline

_MAPS_BAND = "google_maps_avaliacoes_faixa"


def build_application_forest() -> Pipeline:
    """Monta o tratamento das entradas e uma Random Forest ainda sem ajuste."""
    registration_columns = [
        column for column in APPLICATION_CATEGORICAL_FEATURES if column != _MAPS_BAND
    ]
    preprocess = ColumnTransformer(
        [
            (
                "numeric",
                SimpleImputer(strategy="median", keep_empty_features=True),
                list(APPLICATION_NUMERIC_FEATURES),
            ),
            (
                "registration",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="Ausente"),
                    OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30),
                ),
                registration_columns,
            ),
            (
                "maps_band",
                OneHotEncoder(handle_unknown="ignore"),
                [_MAPS_BAND],
            ),
        ]
    )
    forest = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=APPLICATION_RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline([("preprocess", preprocess), ("classifier", forest)])


def build_shared_application_forest(*, match_original: bool = False) -> Pipeline:
    """Monta a floresta do pipeline comum, com opção de isolar o pré-processamento."""
    pipeline = build_pipeline(
        "random_forest", APPLICATION_NUMERIC_FEATURES, APPLICATION_CATEGORICAL_FEATURES
    )
    if match_original:
        pipeline.set_params(model=build_application_forest().named_steps["classifier"])
    return pipeline


def evaluate_application_forest(features: pd.DataFrame, target: pd.Series) -> np.ndarray:
    """Calcula a ROC-AUC de cada fold pela probabilidade da classe positiva."""
    scores, _ = evaluate_application_model(build_application_forest(), features, target)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        help="caminho do CSV de clientes (padrão: customers.csv ou clientes.csv em data/raw/)",
    )
    parser.add_argument(
        "--shared-pipeline",
        action="store_true",
        help="usa a configuração de Random Forest do módulo modeling.py",
    )
    args = parser.parse_args()
    features, target = load_application_data(args.data)
    if args.shared_pipeline:
        pipeline = build_shared_application_forest()
        scores, _ = evaluate_application_model(pipeline, features, target)
    else:
        scores = evaluate_application_forest(features, target)

    for fold, score in enumerate(scores, start=1):
        print(f"Fold {fold}: ROC-AUC = {score:.6f}")
    print(f"ROC-AUC (média ± desvio padrão): {scores.mean():.6f} ± {scores.std():.6f}")


if __name__ == "__main__":
    main()

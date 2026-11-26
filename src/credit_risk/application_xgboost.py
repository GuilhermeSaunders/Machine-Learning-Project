"""Treina e avalia o XGBoost do modelo de aplicação (SCRUM-30).

O XGBoost entra na comparação com a regressão logística (SCRUM-29) e a Random Forest. Para a
comparação ser justa, ele reusa as mesmas peças compartilhadas:

- `load_application_data`: as 10 variáveis disponíveis antes do cadastro;
- `evaluate_application_model`: 5 folds estratificados com `random_state` fixo, os mesmos dos
  outros modelos de aplicação;
- `build_pipeline("xgboost", ...)`: pré-processamento dentro do `Pipeline` (ajustado só no
  treino de cada fold) e hiperparâmetros fixos e conservadores, sem busca.

Rode com `uv run python -m credit_risk.application_xgboost`. A saída tem só métricas agregadas.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from credit_risk.application import (
    APPLICATION_CATEGORICAL_FEATURES,
    APPLICATION_NUMERIC_FEATURES,
    evaluate_application_model,
    load_application_data,
)
from credit_risk.modeling import build_pipeline


def build_application_xgboost() -> Pipeline:
    """XGBoost com o pré-processamento dentro do Pipeline (sem vazamento)."""
    return build_pipeline("xgboost", APPLICATION_NUMERIC_FEATURES, APPLICATION_CATEGORICAL_FEATURES)


def evaluate_application_xgboost(features: pd.DataFrame, target: pd.Series) -> np.ndarray:
    """Calcula a ROC-AUC de cada fold pela probabilidade da classe positiva."""
    scores, _ = evaluate_application_model(build_application_xgboost(), features, target)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data",
        type=Path,
        help="caminho do CSV de clientes (padrão: customers.csv ou clientes.csv em data/raw/)",
    )
    features, target = load_application_data(parser.parse_args().data)
    scores = evaluate_application_xgboost(features, target)

    for fold, score in enumerate(scores, start=1):
        print(f"Fold {fold}: ROC-AUC = {score:.6f}")
    print(f"ROC-AUC (média ± desvio padrão): {scores.mean():.6f} ± {scores.std():.6f}")


if __name__ == "__main__":
    main()

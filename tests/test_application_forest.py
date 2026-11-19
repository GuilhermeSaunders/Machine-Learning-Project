"""Validação do pipeline da Random Forest com dados fictícios."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.application import (
    APPLICATION_CATEGORICAL_FEATURES,
    APPLICATION_NUMERIC_FEATURES,
    application_splits,
    load_application_data,
)
from credit_risk.application_forest import build_application_forest, evaluate_application_forest


def test_application_forest_scores_every_fold_with_open_age_bands(tmp_path):
    target_values = [0, 1] * 25
    customers = pd.DataFrame(
        {
            "id_cliente": [f"synthetic-{number:02d}" for number in range(len(target_values))],
            "inadimplente": target_values,
            "idade_cnpj": ["(50, 150]", "(2400, inf]"] * 25,
            "segmento_cliente": "Segmento fictício",
            "fonte_cliente": "Fonte fictícia",
            "natureza_juridica": "Empresa fictícia",
            "serasa_contagem_negativacoes": 0,
            "serasa_contagem_protestos": 0,
            "serasa_socio_tem_negativacao": None,
            "ifood_contagem_avaliacoes": None,
            "ifood_faixa_preco": None,
            "google_maps_avaliacao": None,
            "google_maps_contagem_avaliacoes": None,
            "google_maps_tem_website": None,
        }
    )
    path = tmp_path / "synthetic_customers.csv"
    customers.to_csv(path, index=False)

    features, target = load_application_data(path)
    scores = evaluate_application_forest(features, target)

    # Só a idade separa as classes. Se a faixa aberta virar nulo, a mediana apaga o sinal.
    assert len(scores) == len(application_splits(target)) == 5
    np.testing.assert_allclose(scores, 1.0)


def test_pipeline_learns_categories_and_imputation_from_training_only():
    features = pd.DataFrame(
        {
            **dict.fromkeys(
                APPLICATION_NUMERIC_FEATURES, [0.0] * 20 + [10.0] * 19 + [np.nan, 1000.0]
            ),
            **dict.fromkeys(APPLICATION_CATEGORICAL_FEATURES, ["Comum"] * 40 + ["Inédita"]),
        }
    )
    features.loc[0, "google_maps_avaliacoes_faixa"] = "Ausente"
    target = pd.Series([0, 1] * 20 + [1])

    pipeline = build_application_forest().fit(features.iloc[:40], target.iloc[:40])

    preprocess = pipeline.named_steps["preprocess"]
    assert preprocess.named_transformers_["numeric"].statistics_[0] == 0
    maps_encoder = preprocess.named_transformers_["maps_band"]
    assert set(maps_encoder.categories_[0]) == {"Ausente", "Comum"}
    assert pipeline.predict_proba(features.iloc[40:]).shape == (1, 2)


def test_application_forest_rejects_misaligned_target():
    features = pd.DataFrame({"idade_cnpj": range(10)})
    target = pd.Series([0, 1] * 5, index=features.index[::-1])

    with pytest.raises(ValueError, match="mesmo índice e a mesma ordem"):
        evaluate_application_forest(features, target)

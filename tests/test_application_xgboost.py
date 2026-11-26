"""Validação do pipeline do XGBoost do modelo de aplicação, com dados fictícios."""

import pandas as pd
import pytest
from xgboost import XGBClassifier

from credit_risk.application import application_splits, load_application_data
from credit_risk.application_xgboost import (
    build_application_xgboost,
    evaluate_application_xgboost,
)


def _synthetic_customers(rows: int) -> pd.DataFrame:
    target_values = [0, 1] * (rows // 2)
    return pd.DataFrame(
        {
            "id_cliente": [f"synthetic-{number:03d}" for number in range(rows)],
            "inadimplente": target_values,
            "idade_cnpj": ["(50, 150]", "(2400, inf]"] * (rows // 2),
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


def test_application_xgboost_uses_the_shared_xgboost_pipeline():
    pipeline = build_application_xgboost()

    assert isinstance(pipeline.named_steps["model"], XGBClassifier)
    assert pipeline.named_steps["model"].random_state == 42


def test_application_xgboost_scores_every_fold_on_the_shared_splits(tmp_path):
    # Só a idade separa as classes. Com 200 linhas, cada folha tem peso suficiente para dividir.
    path = tmp_path / "synthetic_customers.csv"
    _synthetic_customers(200).to_csv(path, index=False)

    features, target = load_application_data(path)
    scores = evaluate_application_xgboost(features, target)

    assert len(scores) == len(application_splits(target)) == 5
    assert (scores > 0.9).all()


def test_application_xgboost_rejects_misaligned_target():
    features = pd.DataFrame({"idade_cnpj": range(10)})
    target = pd.Series([0, 1] * 5, index=features.index[::-1])

    with pytest.raises(ValueError, match="mesmo índice e a mesma ordem"):
        evaluate_application_xgboost(features, target)

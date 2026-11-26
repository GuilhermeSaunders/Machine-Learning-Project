"""Verifica o contrato compartilhado com clientes fictícios."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from credit_risk.application import (
    application_splits,
    build_application_data,
    evaluate_application_model,
    load_application_data,
)


@pytest.fixture
def customers():
    return pd.DataFrame(
        {
            "id_cliente": ["002", "001"],
            "inadimplente": [1, 0],
            "idade_cnpj": ["(150-250]", "(10, 30]"],
            "segmento_cliente": ["Segmento A", "Segmento B"],
            "fonte_cliente": ["Fonte A", None],
            "natureza_juridica": ["Empresa A", "Empresa B"],
            "serasa_contagem_negativacoes": [2, 0],
            "serasa_contagem_protestos": [1, 0],
            "serasa_socio_tem_negativacao": [1, None],
            "ifood_contagem_avaliacoes": [0, None],
            "ifood_faixa_preco": [None, None],
            "google_maps_avaliacao": [None, None],
            "google_maps_contagem_avaliacoes": [200, None],
            "google_maps_tem_website": [0, None],
            "valor_pedido": [100, 250],
        }
    )


def test_load_application_data_keeps_only_agreed_features_and_aligns_target(customers, tmp_path):
    path = tmp_path / "synthetic_customers.csv"
    # "002" vem antes de "10" como texto. A inferência numérica mudaria a ordenação textual.
    customers.assign(id_cliente=["10", "002"]).to_csv(path, index=False, encoding="utf-8-sig")

    features, target = load_application_data(path)

    assert features.columns.tolist() == [
        "idade_cnpj",
        "segmento_cliente",
        "fonte_cliente",
        "natureza_juridica",
        "serasa_tem_negativacao",
        "serasa_contagem_negativacoes",
        "serasa_socio_tem_negativacao",
        "esta_no_ifood",
        "esta_no_google_maps",
        "google_maps_avaliacoes_faixa",
    ]
    assert target.index.equals(features.index)
    assert target.tolist() == [0, 1]
    assert features["idade_cnpj"].tolist() == [20.0, 200.0]
    assert features["serasa_tem_negativacao"].tolist() == [0, 1]
    assert features["serasa_contagem_negativacoes"].tolist() == [0, 2]
    assert features["serasa_socio_tem_negativacao"].isna().tolist() == [True, False]
    assert features["fonte_cliente"].isna().tolist() == [True, False]
    assert features["esta_no_ifood"].tolist() == [0, 1]
    assert features["esta_no_google_maps"].tolist() == [0, 1]
    assert features["google_maps_avaliacoes_faixa"].tolist() == ["Ausente", "200+"]


def test_application_splits_are_stratified_and_repeatable_after_reordering(customers):
    data = pd.concat([customers.iloc[[1]]] * 15 + [customers.iloc[[0]]] * 5, ignore_index=True)
    data["id_cliente"] = [f"synthetic-{number:02d}" for number in range(len(data))]
    features, target = build_application_data(data)
    reordered_features, reordered_target = build_application_data(data.iloc[::-1])
    pd.testing.assert_frame_equal(features, reordered_features)
    pd.testing.assert_series_equal(target, reordered_target)

    folds = application_splits(target)
    repeated_folds = application_splits(reordered_target)

    assert len(folds) == 5
    for (train, validation), (repeated_train, repeated_validation) in zip(
        folds, repeated_folds, strict=True
    ):
        np.testing.assert_array_equal(train, repeated_train)
        np.testing.assert_array_equal(validation, repeated_validation)
        assert not np.intersect1d(train, validation).size
        assert target.iloc[validation].value_counts().to_dict() == {0: 3, 1: 1}
    np.testing.assert_array_equal(
        np.sort(np.concatenate([validation for _, validation in folds])), np.arange(len(data))
    )


def test_rejects_unusable_target_and_duplicate_ids(customers):
    with pytest.raises(ValueError, match="inadimplente deve conter apenas 0 e 1"):
        build_application_data(customers.assign(inadimplente=[None, 0]))
    with pytest.raises(ValueError, match="id_cliente deve ser único"):
        build_application_data(customers.assign(id_cliente=["001", "001"]))
    with pytest.raises(ValueError, match="pelo menos cinco exemplos"):
        application_splits(pd.Series([0] * 10 + [1] * 4))


def test_open_ended_cnpj_age_band_keeps_the_known_limit(customers):
    data = customers.assign(idade_cnpj=["(2400, inf]", "(10, 30]"])
    features, _ = build_application_data(data)
    assert features["idade_cnpj"].tolist() == [20.0, 2400.0]


def test_evaluation_keeps_out_of_fold_probabilities_in_row_order():
    target = pd.Series([0] * 13 + [1] * 7, index=range(10, 30))
    features = pd.DataFrame({"idade_cnpj": range(20)}, index=target.index)

    scores, probabilities = evaluate_application_model(DummyClassifier(), features, target)

    # DummyClassifier usa a proporção do treino. Ela varia entre estes folds.
    assert np.unique(probabilities).size == 2
    for train, validation in application_splits(target):
        np.testing.assert_allclose(probabilities[validation], target.iloc[train].mean())
    np.testing.assert_allclose(scores, np.repeat(0.5, 5))

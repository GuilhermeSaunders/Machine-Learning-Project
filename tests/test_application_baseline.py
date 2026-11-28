"""Testes do baseline de regressão logística do modelo de aplicação. Só dados inventados."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.application import APPLICATION_FEATURES, build_application_data
from credit_risk.application_baseline import build_baseline_pipeline, main, run_baseline
from credit_risk.data import ORDER_COLUMNS

CNPJ_AGE_BANDS = ["(0-100]", "(100-300]", "(300-800]", "(800-2400]"]


def make_customers(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Clientes inventados no formato do CSV. Só as negativações explicam o alvo."""
    rng = np.random.default_rng(seed)
    negativations = rng.integers(0, 4, size=n)
    in_ifood = rng.random(n) < 0.4
    in_maps = rng.random(n) < 0.6
    return pd.DataFrame(
        {
            "id_cliente": [f"cliente-{number:03d}" for number in range(n)],
            "inadimplente": (negativations + rng.normal(scale=0.7, size=n) > 2).astype(int),
            "idade_cnpj": rng.choice(CNPJ_AGE_BANDS, size=n),
            "segmento_cliente": rng.choice(["Segmento 1", "Segmento 2", "Segmento 3"], size=n),
            "fonte_cliente": rng.choice(["Fonte 1", "Fonte 2", None], size=n),
            "natureza_juridica": rng.choice(["Natureza A", "Natureza B"], size=n),
            "serasa_contagem_negativacoes": negativations,
            "serasa_contagem_protestos": rng.integers(0, 2, size=n),
            "serasa_socio_tem_negativacao": rng.choice([0, 1, None], size=n),
            "ifood_contagem_avaliacoes": np.where(in_ifood, rng.integers(0, 300, size=n), None),
            "ifood_faixa_preco": np.where(in_ifood, "$$", None),
            "google_maps_avaliacao": np.where(in_maps, 4.5, None),
            "google_maps_contagem_avaliacoes": np.where(
                in_maps, rng.integers(0, 300, size=n), None
            ),
            "google_maps_tem_website": np.where(in_maps, 1, None),
        }
    )


def test_baseline_reports_mean_std_and_one_auc_per_fold():
    features, target = build_application_data(make_customers())

    summary = run_baseline(features, target)

    folds = [summary[f"auc_fold{number}"] for number in range(1, 6)]
    assert summary["auc_media"] == pytest.approx(np.mean(folds))
    assert summary["auc_desvio"] == pytest.approx(np.std(folds))
    assert summary["auc_media"] > 0.7  # o sinal inventado é forte; o modelo precisa encontrá-lo


def test_baseline_is_reproducible():
    features, target = build_application_data(make_customers())

    assert run_baseline(features, target) == run_baseline(features, target)


def test_baseline_uses_only_variables_known_before_registration():
    features, _ = build_application_data(make_customers())

    assert features.columns.tolist() == list(APPLICATION_FEATURES)
    assert not set(ORDER_COLUMNS) & set(features.columns)


def test_pipeline_fits_imputation_only_on_the_training_data():
    features, target = build_application_data(make_customers())
    features["idade_cnpj"] = np.arange(len(features), dtype="float64")
    features.loc[features.index[:3], "idade_cnpj"] = np.nan
    train = features.iloc[:100]

    pipeline = build_baseline_pipeline().fit(train, target.iloc[:100])

    numeric_steps = pipeline.named_steps["preprocess"].named_transformers_["numericas"]
    fitted_median = numeric_steps.named_steps["simpleimputer"].statistics_[0]  # idade_cnpj
    assert fitted_median == train["idade_cnpj"].median()
    assert fitted_median != features["idade_cnpj"].median()


def test_main_prints_the_summary_and_saves_the_table(tmp_path, capsys):
    data = tmp_path / "synthetic_customers.csv"
    make_customers().to_csv(data, index=False)
    output = tmp_path / "baseline.csv"

    main(["--data", str(data), "--output", str(output)])

    assert "ROC-AUC (média ± desvio padrão)" in capsys.readouterr().out
    table = pd.read_csv(output)
    assert len(table) == 1
    assert {"auc_media", "auc_desvio", "auc_fold1", "auc_fold5"} <= set(table.columns)


def test_main_rejects_writing_under_raw_dir(tmp_path, monkeypatch, capsys):
    raw_dir = tmp_path / "raw"
    monkeypatch.setattr("credit_risk.application_baseline.RAW_DIR", raw_dir)

    with pytest.raises(SystemExit) as error:
        main(["--output", str(raw_dir / "nested" / "result.csv")])

    assert error.value.code == 2
    assert "fora de data/raw/" in capsys.readouterr().err
    assert not raw_dir.exists()


def test_main_rejects_overwriting_explicit_input_outside_raw(tmp_path, capsys):
    data = tmp_path / "customers.csv"
    original = b"id_cliente\nsynthetic\n"
    data.write_bytes(original)

    with pytest.raises(SystemExit) as error:
        main(["--data", str(data), "--output", str(data)])

    assert error.value.code == 2
    assert "sobrescrever o CSV de entrada" in capsys.readouterr().err
    assert data.read_bytes() == original

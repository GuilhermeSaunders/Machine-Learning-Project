"""Baseline do modelo de aplicação: regressão logística avaliada por ROC-AUC (SCRUM-29).

O baseline é a régua dos outros algoritmos: só vale trocar de modelo se ele ganhar daqui nos
**mesmos folds**. Por isso o baseline reusa três peças compartilhadas:

- `load_application_data`: as 10 variáveis disponíveis antes do cadastro (nada de pedidos);
- `application_splits`: 5 folds estratificados com `random_state` fixo;
- `build_pipeline("regressao_logistica", ...)`: imputação, agrupamento de categorias raras,
  one-hot e escala dentro de um `Pipeline`, reajustado só no treino de cada fold.

Rode com `uv run python -m credit_risk.application_baseline`. A saída tem só métricas agregadas
(ROC-AUC por fold, média e desvio) e é gravada em `deliverables/findings/tables/`. O `.gitignore`
deixa todo `*.csv` fora do Git, então os números vão para o relatório 08.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from credit_risk.application import (
    APPLICATION_CATEGORICAL_FEATURES,
    APPLICATION_NUMERIC_FEATURES,
    application_splits,
    load_application_data,
)
from credit_risk.data import RAW_DIR, ROOT, find_customers_file
from credit_risk.modeling import build_pipeline, cross_validate_auc, summarize_auc

RESULTS_PATH = (
    ROOT / "deliverables" / "findings" / "tables" / "08-application-logistic-baseline.csv"
)


def build_baseline_pipeline() -> Pipeline:
    """Regressão logística com o pré-processamento dentro do Pipeline (sem vazamento)."""
    return build_pipeline(
        "regressao_logistica", APPLICATION_NUMERIC_FEATURES, APPLICATION_CATEGORICAL_FEATURES
    )


def run_baseline(features: pd.DataFrame, target: pd.Series) -> dict[str, float]:
    """ROC-AUC média, desvio e valor de cada fold, nos folds compartilhados da aplicação."""
    folds = application_splits(target)
    aucs = cross_validate_auc(build_baseline_pipeline(), features, target, folds)
    return summarize_auc(aucs)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data",
        type=Path,
        help="CSV de clientes (padrão: customers.csv ou clientes.csv em data/raw/)",
    )
    parser.add_argument("--output", type=Path, default=RESULTS_PATH, help="onde gravar a tabela")
    args = parser.parse_args(argv)

    output_path = args.output.resolve()
    if output_path.is_relative_to(RAW_DIR.resolve()):
        parser.error("--output deve ficar fora de data/raw/.")

    data_path = (args.data or find_customers_file()).resolve()
    if output_path == data_path or (
        output_path.exists() and data_path.exists() and output_path.samefile(data_path)
    ):
        parser.error("--output não pode sobrescrever o CSV de entrada.")

    features, target = load_application_data(data_path)
    summary = run_baseline(features, target)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).round(6).to_csv(output_path, index=False)

    for fold in range(1, 6):
        print(f"Fold {fold}: ROC-AUC = {summary[f'auc_fold{fold}']:.3f}")
    print(
        f"ROC-AUC (média ± desvio padrão): {summary['auc_media']:.3f} ± {summary['auc_desvio']:.3f}"
    )


if __name__ == "__main__":
    main()

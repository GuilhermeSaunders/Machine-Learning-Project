"""Comparação dos modelos do comportamental por ROC-AUC (SCRUM-32 e SCRUM-33).

Todas as variantes usam a mesma população (clientes com 2 pedidos ou mais) e os mesmos cinco
folds, então as diferenças de ROC-AUC vêm do modelo e das variáveis, não da divisão dos dados.

Variantes, para cada algoritmo de `credit_risk.modeling.MODEL_NAMES`:

- `aplicacao`: só as variáveis de aplicação. Responde "o histórico melhora a ordenação?".
- `comportamental` com o último pedido **fora** (padrão, sem risco de vazamento).
- `comportamental` com o último pedido **dentro** (sensibilidade): se a ROC-AUC subir muito,
  é sinal de que o último pedido carrega o calote.

Rode com `uv run python -m credit_risk.behavioral_models`. A saída tem só métricas agregadas
(ROC-AUC por fold) e é gravada em `deliverables/findings/tables/`. O `.gitignore` deixa todo
`*.csv` fora do Git (proteção dos dados), então os números vão para o relatório 06.
"""

from collections.abc import Sequence

import pandas as pd

from credit_risk.application import APPLICATION_CATEGORICAL_FEATURES, APPLICATION_NUMERIC_FEATURES
from credit_risk.behavioral import (
    BEHAVIORAL_CATEGORICAL_FEATURES,
    BEHAVIORAL_NUMERIC_FEATURES,
    behavioral_splits,
    load_behavioral_data,
)
from credit_risk.data import ROOT
from credit_risk.modeling import MODEL_NAMES, build_pipeline, cross_validate_auc, summarize_auc

RESULTS_PATH = ROOT / "deliverables" / "findings" / "tables" / "06-behavioral-models.csv"


def compare_models(
    X_excluded: pd.DataFrame,
    X_all_orders: pd.DataFrame,
    y: pd.Series,
    *,
    models: Sequence[str] = MODEL_NAMES,
) -> pd.DataFrame:
    """Uma linha por (variáveis, último pedido, modelo), com a ROC-AUC média, o desvio e os folds.

    `X_excluded` e `X_all_orders` são as duas versões de `load_behavioral_data` (sem e com o
    último pedido). As duas precisam ter os mesmos clientes, na mesma ordem.
    """
    if len(X_excluded) != len(X_all_orders) or len(X_excluded) != len(y):
        raise ValueError("As duas versões da base e o alvo precisam ter os mesmos clientes.")

    folds = behavioral_splits(y)
    variants = [
        ("aplicacao", "nao_usa", X_excluded, APPLICATION_NUMERIC_FEATURES,
         APPLICATION_CATEGORICAL_FEATURES),
        ("comportamental", "fora", X_excluded, BEHAVIORAL_NUMERIC_FEATURES,
         BEHAVIORAL_CATEGORICAL_FEATURES),
        ("comportamental", "dentro", X_all_orders, BEHAVIORAL_NUMERIC_FEATURES,
         BEHAVIORAL_CATEGORICAL_FEATURES),
    ]  # fmt: skip

    rows = []
    for variables, last_order, X, numeric, categorical in variants:
        for model in models:
            pipeline = build_pipeline(model, numeric, categorical)
            aucs = cross_validate_auc(pipeline, X, y, folds)
            rows.append(
                {
                    "variaveis": variables,
                    "ultimo_pedido": last_order,
                    "modelo": model,
                    **summarize_auc(aucs),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    X_excluded, y = load_behavioral_data(exclude_last_order=True)
    X_all_orders, y_all = load_behavioral_data(exclude_last_order=False)
    if not y.equals(y_all):
        raise ValueError("As duas versões da base não têm os mesmos clientes na mesma ordem.")

    results = compare_models(X_excluded, X_all_orders, y)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.round(4).to_csv(RESULTS_PATH, index=False)

    table = results[["variaveis", "ultimo_pedido", "modelo", "auc_media", "auc_desvio"]]
    print(table.round(3).to_string(index=False))
    print(f"\nTabela completa (com os folds) em {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

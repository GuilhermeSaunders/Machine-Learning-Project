"""Reprodução das análises do relatório final (Tabelas I a VI e Figuras 2 e 3).

O relatório final compara os três algoritmos com três protocolos de validação, testa as
diferenças com o teste t corrigido e investiga se o histórico de pedidos melhora a ordenação. Este
módulo refaz tudo a partir dos CSVs originais, com os mesmos pipelines de `credit_risk.modeling`,
para que cada número do relatório possa ser conferido e reproduzido.

Protocolos (seção III do relatório):

- **Fixo:** hiperparâmetros fixados antes de olhar os resultados (`modeling.py`), nos 5 folds
  compartilhados (`application_splits`, semente 42).
- **Aninhado:** em cada um dos 5 folds externos, um `GridSearchCV` com 3 folds internos escolhe os
  hiperparâmetros só com o treino daquele fold; o escolhido é avaliado no fold externo.
- **Repetido:** os hiperparâmetros fixos em 5 folds × 10 repetições (50 folds), usados nos testes.

Rode com `uv run python -m credit_risk.report_analyses` (leva alguns minutos). A saída tem só
agregados: ROC-AUCs, p-valores, contagens e taxas por grupo. As tabelas completas vão para
`deliverables/findings/tables/09-*.csv` (fora do Git, como todo CSV) e as figuras para
`deliverables/findings/figures/09-report-reproduction/`. Os números entram no relatório 09.
"""

import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_risk.application import (
    APPLICATION_CATEGORICAL_FEATURES,
    APPLICATION_FEATURES,
    APPLICATION_NUMERIC_FEATURES,
    application_splits,
    build_application_data,
)
from credit_risk.behavioral import (
    BEHAVIORAL_CATEGORICAL_FEATURES,
    BEHAVIORAL_NUMERIC_FEATURES,
    MIN_ORDERS,
    ORDER_FEATURES,
    behavioral_splits,
    build_behavioral_data,
)
from credit_risk.data import ROOT, load_customers, load_orders
from credit_risk.evaluation import (
    bonferroni_alpha,
    compare_paired,
    friedman_p,
    repeated_splits,
    risk_groups,
    score_diagnostics,
    size_ratio,
    univariate_auc,
)
from credit_risk.features import interval_midpoint
from credit_risk.modeling import MODEL_NAMES, RANDOM_STATE, build_pipeline, cross_validate_auc
from credit_risk.serasa import build_serasa_count_features, build_serasa_creditor_features

TABLES_DIR = ROOT / "deliverables" / "findings" / "tables"
FIGURES_DIR = ROOT / "deliverables" / "findings" / "figures" / "09-report-reproduction"
PREFIX = "09-"

LABELS = {"regressao_logistica": "RL", "random_forest": "RF", "xgboost": "XGB"}
PAIRS = (
    ("random_forest", "regressao_logistica"),
    ("xgboost", "regressao_logistica"),
    ("xgboost", "random_forest"),
)

# Espaços de busca da seção III. O resto dos hiperparâmetros fica como em `modeling.py`.
PARAM_GRIDS = {
    "regressao_logistica": {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
    "random_forest": {
        "model__max_depth": [None, 4, 8],
        "model__min_samples_leaf": [1, 5, 10, 20],
        "model__max_features": ["sqrt", 0.5],
    },
    "xgboost": {
        "model__max_depth": [2, 3, 4],
        "model__learning_rate": [0.03, 0.1],
        "model__n_estimators": [100, 300],
        "model__min_child_weight": [1, 5],
    },
}
INNER_SPLITS = 3
SMALL_GROUP = 30  # grupos menores que isso não sustentam conclusões (e não têm a taxa impressa)

# Quatro faixas de idade do CNPJ, em dias, para a análise multivariada (cada célula com mais de
# 200 clientes): menos de 1 ano, de 1 a 4,4 anos, de 4,4 a 13,7 anos e mais de 13,7 anos. Os
# cortes caem entre os pontos médios das faixas originais, então cada faixa vai inteira para um
# grupo.
AGE_EDGES = (365, 1600, 5000)
AGE_LABELS = ("<1 ano", "1–4,4 anos", "4,4–13,7 anos", ">13,7 anos")

APP_NUMERIC = list(APPLICATION_NUMERIC_FEATURES)
APP_CATEGORICAL = list(APPLICATION_CATEGORICAL_FEATURES)
BEH_NUMERIC = list(BEHAVIORAL_NUMERIC_FEATURES)
BEH_CATEGORICAL = list(BEHAVIORAL_CATEGORICAL_FEATURES)


# --- Bases ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Bases:
    """As bases do relatório, todas na ordem do ID textual (a de `build_application_data`)."""

    customers: pd.DataFrame  # tabela de clientes original, como texto
    orders: pd.DataFrame
    app_X: pd.DataFrame
    app_y: pd.Series
    beh_X: pd.DataFrame  # comportamental sem o último pedido (a versão defendida)
    beh_X_all: pd.DataFrame  # comportamental com o último pedido (sensibilidade)
    beh_y: pd.Series
    recurrent: np.ndarray  # posição de cada cliente do comportamental na base de aplicação


def order_by_id(customers: pd.DataFrame) -> pd.DataFrame:
    """Ordena os clientes pelo ID textual, como `build_application_data`."""
    identifiers = customers["id_cliente"].astype("string").str.strip().replace("", pd.NA)
    return customers.iloc[identifiers.argsort(kind="stable").to_numpy()].reset_index(drop=True)


def recurrent_positions(customers: pd.DataFrame, orders: pd.DataFrame) -> np.ndarray:
    """Posições, na base de aplicação, dos clientes com `MIN_ORDERS` pedidos ou mais.

    A ordem é a da base comportamental, então a posição `i` corresponde à linha `i` dela.
    `customers` precisa estar na ordem de `order_by_id`.
    """
    identifiers = customers["id_cliente"].astype("string").str.strip().to_numpy(dtype=str)
    per_customer = orders["id_cliente"].astype("string").str.strip().value_counts()
    eligible = set(per_customer.index[per_customer >= MIN_ORDERS])
    selected = np.sort([value for value in identifiers if value in eligible])
    positions = pd.Index(identifiers).get_indexer(selected)
    if (positions < 0).any():
        raise ValueError("Há clientes do comportamental que não estão na base de aplicação.")
    return positions


def load_bases() -> Bases:
    """Lê os CSVs originais (sem alterá-los) e monta as bases usadas no relatório."""
    customers = order_by_id(load_customers(as_text=True))
    orders = load_orders()
    app_X, app_y = build_application_data(customers)
    beh_X, beh_y = build_behavioral_data(customers, orders, exclude_last_order=True)
    beh_X_all, beh_y_all = build_behavioral_data(customers, orders, exclude_last_order=False)
    recurrent = recurrent_positions(customers, orders)

    # Conferências de alinhamento (mensagens sem valores de clientes).
    if not beh_y.equals(beh_y_all):
        raise ValueError("As duas versões do comportamental não têm os mesmos clientes.")
    if not np.array_equal(app_y.to_numpy()[recurrent], beh_y.to_numpy()):
        raise ValueError("Os recorrentes não estão alinhados com a base de aplicação.")
    app_part = app_X.iloc[recurrent][list(APPLICATION_FEATURES)].reset_index(drop=True)
    if not app_part.equals(beh_X[list(APPLICATION_FEATURES)].reset_index(drop=True)):
        raise ValueError("As variáveis de aplicação dos recorrentes diferem entre as bases.")
    return Bases(customers, orders, app_X, app_y, beh_X, beh_X_all, beh_y, recurrent)


def extra_application_features(customers: pd.DataFrame) -> pd.DataFrame:
    """Variáveis testadas depois de fixar o modelo: capital social, credores e protestos.

    `customers` precisa estar na ordem de `order_by_id`. Credores inválidos (listas fora do
    formato) ficam nulos e são imputados no Pipeline, só no treino de cada fold.
    """
    creditors = build_serasa_creditor_features(customers, segments=())
    counts = build_serasa_count_features(customers)
    return pd.DataFrame(
        {
            "capital_social": interval_midpoint(customers["capital_social"]),
            "serasa_credores_observados": creditors["serasa_credores_observados"].astype("float64"),
            "serasa_segmentos_distintos": creditors["serasa_segmentos_distintos"].astype("float64"),
            "serasa_contagem_protestos": counts["serasa_contagem_protestos"].astype("float64"),
        }
    )


def age_group(age_days: pd.Series) -> pd.Series:
    """Agrupa a idade do CNPJ (ponto médio, em dias) nas quatro faixas de `AGE_LABELS`."""
    return pd.cut(
        age_days, bins=(-np.inf, *AGE_EDGES, np.inf), right=False, labels=list(AGE_LABELS)
    ).astype("object")


def partner_age_cell(features: pd.DataFrame) -> pd.Series:
    """As 8 células sócio negativado × faixa de idade, como uma categoria (para a interação)."""
    partner = features["serasa_socio_tem_negativacao"].map(
        {0.0: "sem sócio neg.", 1.0: "sócio neg."}
    )
    return partner + " | " + age_group(features["idade_cnpj"])


# --- Validação --------------------------------------------------------------------------------


def fold_aucs(
    model: str,
    X: pd.DataFrame,
    y: pd.Series,
    folds,
    numeric: Sequence[str],
    categorical: Sequence[str],
) -> np.ndarray:
    """ROC-AUC de cada fold, com o Pipeline reajustado do zero em cada treino."""
    pipeline = build_pipeline(model, numeric, categorical)
    return np.asarray(cross_validate_auc(pipeline, X, y, folds), dtype="float64")


def _params_label(params: dict) -> str:
    return ", ".join(f"{name.removeprefix('model__')}={value}" for name, value in params.items())


def nested_search(
    model: str,
    X: pd.DataFrame,
    y: pd.Series,
    outer_folds,
    numeric: Sequence[str],
    categorical: Sequence[str],
    *,
    grid: dict | None = None,
    inner_splits: int = INNER_SPLITS,
) -> tuple[np.ndarray, list[str]]:
    """Validação cruzada aninhada: ROC-AUC de cada fold externo e a combinação escolhida nele."""
    aucs, chosen = [], []
    for train, validation in outer_folds:
        search = GridSearchCV(
            build_pipeline(model, numeric, categorical),
            grid if grid is not None else PARAM_GRIDS[model],
            scoring="roc_auc",
            cv=StratifiedKFold(inner_splits, shuffle=True, random_state=RANDOM_STATE),
            error_score="raise",
        )
        search.fit(X.iloc[train], y.iloc[train])
        probabilities = search.predict_proba(X.iloc[validation])[:, 1]
        aucs.append(roc_auc_score(y.iloc[validation], probabilities))
        chosen.append(_params_label(search.best_params_))
    return np.asarray(aucs, dtype="float64"), chosen


def whole_base_search(
    model: str,
    X: pd.DataFrame,
    y: pd.Series,
    folds,
    numeric: Sequence[str],
    categorical: Sequence[str],
    *,
    grid: dict | None = None,
) -> str:
    """Combinação que a busca escolheria olhando a base inteira (só para comparação)."""
    search = GridSearchCV(
        build_pipeline(model, numeric, categorical),
        grid if grid is not None else PARAM_GRIDS[model],
        scoring="roc_auc",
        cv=list(folds),
        error_score="raise",
        refit=False,
    )
    search.fit(X, y)
    return _params_label(search.best_params_)


def compare_algorithms(
    X: pd.DataFrame,
    y: pd.Series,
    numeric: Sequence[str],
    categorical: Sequence[str],
    fixed_folds,
    repeated_folds,
    *,
    models: Sequence[str] = MODEL_NAMES,
    grids: dict | None = None,
    inner_splits: int = INNER_SPLITS,
    search: bool = True,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Tabela II: os três protocolos para cada algoritmo, mais as escolhas da busca.

    Devolve a tabela e as ROC-AUCs dos 50 folds repetidos de cada algoritmo (para os testes).
    """
    grids = grids if grids is not None else PARAM_GRIDS
    rows, repeated_scores = [], {}
    for model in models:
        fixed = fold_aucs(model, X, y, fixed_folds, numeric, categorical)
        repeated = fold_aucs(model, X, y, repeated_folds, numeric, categorical)
        row = {
            "modelo": LABELS[model],
            "fixa_media": fixed.mean(),
            "fixa_desvio": fixed.std(),
            "repetida_media": repeated.mean(),
            "repetida_desvio": repeated.std(),
        }
        if search:
            nested, chosen = nested_search(
                model,
                X,
                y,
                fixed_folds,
                numeric,
                categorical,
                grid=grids[model],
                inner_splits=inner_splits,
            )
            row |= {
                "aninhada_media": nested.mean(),
                "aninhada_desvio": nested.std(),
                "escolhas_por_fold": " | ".join(chosen),
                "escolha_base_inteira": whole_base_search(
                    model, X, y, fixed_folds, numeric, categorical, grid=grids[model]
                ),
            }
        rows.append(row)
        repeated_scores[model] = repeated
    return pd.DataFrame(rows), repeated_scores


def pairwise_tests(scores: dict[str, np.ndarray], ratio: float) -> tuple[pd.DataFrame, float]:
    """Tabela III: os três pares pelo teste t corrigido, e o p do Friedman (triagem)."""
    rows = [
        {"par": f"{LABELS[a]} − {LABELS[b]}", **compare_paired(scores[a], scores[b], ratio)}
        for a, b in PAIRS
    ]
    friedman = friedman_p(*(scores[model] for model in MODEL_NAMES))
    return pd.DataFrame(rows), friedman


# --- O histórico ajuda? (Tabela IV) -------------------------------------------------------------


def _fit_predict(
    pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame
) -> np.ndarray:
    return pipeline.fit(X_train, y_train).predict_proba(X_test)[:, 1]


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def _stack_inputs(score: np.ndarray, rows: pd.DataFrame) -> pd.DataFrame:
    inputs = rows[list(ORDER_FEATURES)].reset_index(drop=True)
    return inputs.assign(score_aplicacao_logit=_logit(np.asarray(score)))


def _stacker() -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(max_iter=2000),
    )


def history_versus_application(
    app_X: pd.DataFrame,
    app_y: pd.Series,
    beh_X: pd.DataFrame,
    beh_y: pd.Series,
    recurrent: np.ndarray,
    folds,
    *,
    stack_splits: int = 5,
) -> dict[str, np.ndarray]:
    """Tabela IV: comportamental contra modelos de aplicação, nos mesmos recorrentes e folds.

    Em cada fold dos recorrentes:

    - `comportamental`: logística com as 18 variáveis, treinada nos recorrentes de treino;
    - `aplicacao_rl_662`: logística só com as 10 variáveis de aplicação, nos recorrentes de treino;
    - `aplicacao_rl_3000` e `aplicacao_rf_3000`: treinados em todos os clientes, menos os
      recorrentes de validação (é assim que o modelo de aplicação seria usado na prática);
    - `empilhado`: logística com o score da RF de aplicação (em logit) e os 8 agregados. Os scores
      dos recorrentes de treino vêm de validação cruzada interna, para não serem otimistas.
    """
    names = (
        "comportamental",
        "aplicacao_rl_662",
        "aplicacao_rl_3000",
        "aplicacao_rf_3000",
        "empilhado",
    )
    scores = {name: [] for name in names}
    app_columns = list(APPLICATION_FEATURES)
    everyone = np.arange(len(app_X))
    for train, validation in folds:
        y_validation = beh_y.iloc[validation]
        held_out = recurrent[validation]
        pool = np.setdiff1d(everyone, held_out)

        behavioral = _fit_predict(
            build_pipeline("regressao_logistica", BEH_NUMERIC, BEH_CATEGORICAL),
            beh_X.iloc[train],
            beh_y.iloc[train],
            beh_X.iloc[validation],
        )
        logistic_662 = _fit_predict(
            build_pipeline("regressao_logistica", APP_NUMERIC, APP_CATEGORICAL),
            beh_X.iloc[train][app_columns],
            beh_y.iloc[train],
            beh_X.iloc[validation][app_columns],
        )
        logistic_3000 = _fit_predict(
            build_pipeline("regressao_logistica", APP_NUMERIC, APP_CATEGORICAL),
            app_X.iloc[pool],
            app_y.iloc[pool],
            app_X.iloc[held_out],
        )
        forest_3000 = _fit_predict(
            build_pipeline("random_forest", APP_NUMERIC, APP_CATEGORICAL),
            app_X.iloc[pool],
            app_y.iloc[pool],
            app_X.iloc[held_out],
        )
        out_of_fold = cross_val_predict(
            build_pipeline("random_forest", APP_NUMERIC, APP_CATEGORICAL),
            app_X.iloc[pool],
            app_y.iloc[pool],
            cv=StratifiedKFold(stack_splits, shuffle=True, random_state=RANDOM_STATE),
            method="predict_proba",
        )[:, 1]
        train_in_pool = pd.Index(pool).get_indexer(recurrent[train])
        stacked = _fit_predict(
            _stacker(),
            _stack_inputs(out_of_fold[train_in_pool], beh_X.iloc[train]),
            beh_y.iloc[train],
            _stack_inputs(forest_3000, beh_X.iloc[validation]),
        )

        for name, probabilities in zip(
            names,
            (behavioral, logistic_662, logistic_3000, forest_3000, stacked),
            strict=True,
        ):
            scores[name].append(roc_auc_score(y_validation, probabilities))
    return {name: np.asarray(values, dtype="float64") for name, values in scores.items()}


def comparisons_table(
    scores: dict[str, np.ndarray], pairs: Sequence[tuple[str, str, str]], ratio: float
) -> pd.DataFrame:
    """Uma linha por comparação com médias, diferença, teste t e IC de 95% corrigidos."""
    rows = []
    for label, a, b in pairs:
        rows.append(
            {
                "comparacao": label,
                "auc_a": scores[a].mean(),
                "auc_b": scores[b].mean(),
                **compare_paired(scores[a], scores[b], ratio),
            }
        )
    return pd.DataFrame(rows)


# --- Diagnóstico e interpretação (Tabelas V e VI) ------------------------------------------------


def out_of_fold_probabilities(
    model: str,
    X: pd.DataFrame,
    y: pd.Series,
    folds,
    numeric: Sequence[str],
    categorical: Sequence[str],
) -> np.ndarray:
    """Probabilidade de cada cliente prevista pelo modelo do fold em que ele foi validação."""
    pipeline = build_pipeline(model, numeric, categorical)
    return cross_val_predict(pipeline, X, y, cv=list(folds), method="predict_proba")[:, 1]


def policy_example(groups: pd.DataFrame) -> dict[str, float]:
    """Números do exemplo de política: o que acontece se o decil de maior risco for barrado.

    `groups` vem de `risk_groups`, com o grupo de maior risco por último.
    """
    defaulters = groups["inadimplentes"].sum()
    top = groups.iloc[-1]
    rest = groups.iloc[:-1]
    return {
        "inadimplentes_no_grupo_de_maior_risco": int(top["inadimplentes"]),
        "parcela_dos_inadimplentes_no_grupo_de_maior_risco": top["inadimplentes"] / defaulters,
        "parcela_dos_inadimplentes_nos_dois_grupos_de_maior_risco": (
            groups.iloc[-2:]["inadimplentes"].sum() / defaulters
        ),
        "taxa_geral": defaulters / groups["clientes"].sum(),
        "taxa_dos_demais_grupos": rest["inadimplentes"].sum() / rest["clientes"].sum(),
        "bons_clientes_no_grupo_de_maior_risco": int(top["clientes"] - top["inadimplentes"]),
    }


def top_group_range(
    target: Sequence[int],
    probabilities: Sequence[float],
    n_groups: int,
    *,
    n_orders: int = 200,
    seed: int = RANDOM_STATE,
) -> tuple[int, int]:
    """Menor e maior número de inadimplentes no grupo de maior risco, variando o desempate.

    Clientes com o mesmo perfil recebem o mesmo score, e dividir em grupos de mesmo tamanho exige
    desempatar. Aqui o desempate é sorteado `n_orders` vezes, para medir o quanto isso pesa.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(target)
    p = np.asarray(probabilities, dtype="float64")
    size = int(risk_groups(y, p, n_groups).iloc[-1]["clientes"])
    counts = []
    for _ in range(n_orders):
        order = np.lexsort((rng.random(len(p)), p))  # ordena pelo score; empates ao acaso
        counts.append(int(y[order[-size:]].sum()))
    return min(counts), max(counts)


def forest_permutation_importance(
    X: pd.DataFrame,
    y: pd.Series,
    folds,
    numeric: Sequence[str],
    categorical: Sequence[str],
    *,
    n_repeats: int = 10,
) -> pd.Series:
    """Queda média da ROC-AUC de validação ao embaralhar cada variável (Random Forest)."""
    importances = []
    for train, validation in folds:
        model = build_pipeline("random_forest", numeric, categorical)
        model.fit(X.iloc[train], y.iloc[train])
        result = permutation_importance(
            model,
            X.iloc[validation],
            y.iloc[validation],
            scoring="roc_auc",
            n_repeats=n_repeats,
            random_state=RANDOM_STATE,
        )
        importances.append(result.importances_mean)
    return pd.Series(np.mean(importances, axis=0), index=X.columns).sort_values(ascending=False)


def logistic_coefficients(
    X: pd.DataFrame, y: pd.Series, numeric: Sequence[str], categorical: Sequence[str]
) -> pd.Series:
    """Coeficientes padronizados das variáveis numéricas da logística, do maior |coef| ao menor.

    Com o `StandardScaler`, cada coeficiente diz quanto o log das chances muda com um desvio
    padrão da variável. As categóricas (one-hot) ficam de fora: não têm essa leitura.
    """
    model = build_pipeline("regressao_logistica", numeric, categorical).fit(X, y)
    names = model[:-1].get_feature_names_out()
    coefficients = pd.Series(model[-1].coef_[0], index=names)
    wanted = [f"numericas__{column}" for column in numeric]
    selected = coefficients[wanted].rename(lambda name: name.removeprefix("numericas__"))
    return selected.sort_values(key=np.abs, ascending=False)


# --- Exploração (seção II) ------------------------------------------------------------------------


def duplicate_counts(table: pd.DataFrame, ignore: Sequence[str]) -> dict[str, int]:
    """Linhas idênticas em todas as colunas, exceto as de `ignore` (identificadores).

    `linhas_envolvidas` conta todas as linhas de cada grupo repetido; `copias_extras` conta só as
    que sobram além da primeira.
    """
    columns = [column for column in table.columns if column not in ignore]
    return {
        "linhas_envolvidas": int(table.duplicated(subset=columns, keep=False).sum()),
        "copias_extras": int(table.duplicated(subset=columns, keep="first").sum()),
    }


def open_ended_labels(values: pd.Series) -> list[str]:
    """Rótulos de faixa sem limite superior ou inferior (com "inf"), em ordem alfabética."""
    labels = values.dropna().astype(str).unique()
    return sorted(label for label in labels if "inf" in label.lower())


def iqr_outlier_share(values: pd.Series) -> float:
    """Fração dos valores fora de [Q1 − 1,5·IQR, Q3 + 1,5·IQR]."""
    known = values.dropna()
    q1, q3 = known.quantile([0.25, 0.75])
    spread = q3 - q1
    return float(((known < q1 - 1.5 * spread) | (known > q3 + 1.5 * spread)).mean())


def group_rates(target: pd.Series, groups: pd.Series) -> pd.DataFrame:
    """Clientes, inadimplentes e taxa por grupo (nulos viram o grupo "ausente")."""
    labels = groups.astype("object").where(groups.notna(), "ausente")
    table = pd.DataFrame({"grupo": labels, "y": target.to_numpy()}).groupby("grupo")["y"]
    return pd.DataFrame(
        {"clientes": table.size(), "inadimplentes": table.sum(), "taxa": table.mean()}
    )


def exploration_summary(bases: Bases) -> dict[str, object]:
    """Agregados da seção II: estrutura, nulos, duplicadas, outliers e cobertura dos pedidos."""
    customers, orders, y = bases.customers, bases.orders, bases.app_y
    ids = customers["id_cliente"].astype("string").str.strip()
    order_ids = orders["id_cliente"].astype("string").str.strip()
    per_customer = order_ids.value_counts()
    with_orders = ids.isin(per_customer.index)
    capital = interval_midpoint(customers["capital_social"])
    maps_present = bases.app_X["esta_no_google_maps"] == 1
    website = pd.to_numeric(customers["google_maps_tem_website"], errors="coerce")
    ifood_count = customers["ifood_contagem_avaliacoes"].notna()
    ifood_price = customers["ifood_faixa_preco"].notna()
    order_delay = interval_midpoint(orders["atraso"].astype("string"))
    order_delay = order_delay.fillna(pd.to_numeric(orders["atraso"], errors="coerce"))

    summary: dict[str, object] = {
        "clientes": len(customers),
        "colunas_clientes": customers.shape[1],
        "inadimplentes": int(y.sum()),
        "taxa_geral": float(y.mean()),
        "pedidos": len(orders),
        "colunas_pedidos": orders.shape[1],
        "periodo_pedidos": (
            f"{orders['data_entrega'].min():%Y-%m} a {orders['data_entrega'].max():%Y-%m}"
        ),
        "nulos_pedidos": orders[["valor", "atraso"]].isna().sum().to_dict(),
        "clientes_com_pedido": int(with_orders.sum()),
        "clientes_com_2_ou_mais_pedidos": int((per_customer >= MIN_ORDERS).sum()),
        "mediana_pedidos_por_cliente": float(per_customer.median()),
        "clientes_sem_pedido": int((~with_orders).sum()),
        "taxa_clientes_sem_pedido": float(y[~with_orders.to_numpy()].mean()),
        "recorrentes": len(bases.beh_y),
        "inadimplentes_recorrentes": int(bases.beh_y.sum()),
        "taxa_recorrentes": float(bases.beh_y.mean()),
        "valores_distintos": {
            column: int(customers[column].nunique(dropna=True))
            for column in (
                "uf",
                "segmento_cliente",
                "natureza_juridica",
                "fonte_cliente",
                "municipio",
                "cnae_codigo",
                "idade_cnpj",
                "capital_social",
                "serasa_contagem_negativacoes",
                "serasa_contagem_protestos",
            )
        },
        "nulos_percentual": (customers.isna().mean()[lambda share: share > 0] * 100).to_dict(),
        "duplicadas_clientes": duplicate_counts(customers, ["id_cliente"]),
        "duplicadas_pedidos": duplicate_counts(orders, ["id_pedido"]),
        "faixas_abertas": {
            column: open_ended_labels(table[column])
            for table, column in (
                (customers, "idade_cnpj"),
                (customers, "capital_social"),
                (orders, "valor"),
                (orders, "atraso"),
            )
        },
        "capital_social_nao_convertido": int(
            (capital.isna() & customers["capital_social"].notna()).sum()
        ),
        "capital_social_assimetria": float(capital.skew()),
        "capital_social_fora_iqr": iqr_outlier_share(capital),
        "negativados": float(bases.app_X["serasa_tem_negativacao"].mean()),
        "atraso_menor_ponto_medio": float(order_delay.min()),
        "google_maps_presentes": int(maps_present.sum()),
        "google_maps_presentes_com_site": int((website[maps_present.to_numpy()] == 1).sum()),
        "google_maps_nota_preenchida": int(customers["google_maps_avaliacao"].notna().sum()),
        "ifood_presentes": int(bases.app_X["esta_no_ifood"].sum()),
        "ifood_so_com_faixa_de_preco": int((ifood_price & ~ifood_count).sum()),
        "ifood_so_com_contagem": int((ifood_count & ~ifood_price).sum()),
        "ifood_com_as_duas": int((ifood_count & ifood_price).sum()),
        "idade_menor_faixa_clientes": int(customers["idade_cnpj"].value_counts().min()),
    }
    return summary


def univariate_table(bases: Bases, extra: pd.DataFrame) -> pd.DataFrame:
    """Tabela I: ROC-AUC de cada variável numérica usada sozinha como score."""
    rows = []
    application = bases.app_X.join(extra[["capital_social", "serasa_contagem_protestos"]])
    for column in (
        "idade_cnpj",
        "serasa_socio_tem_negativacao",
        "serasa_tem_negativacao",
        "serasa_contagem_negativacoes",
        "serasa_contagem_protestos",
        "capital_social",
        "esta_no_google_maps",
        "esta_no_ifood",
    ):
        auc, used = univariate_auc(bases.app_y, application[column])
        rows.append({"base": "aplicação", "variavel": column, "auc": auc, "clientes": used})
    for column in ORDER_FEATURES:
        auc, used = univariate_auc(bases.beh_y, bases.beh_X[column])
        rows.append({"base": "histórico", "variavel": column, "auc": auc, "clientes": used})
    table = pd.DataFrame(rows)
    return table.assign(distancia=(table["auc"] - 0.5).abs())


def spearman_matrix(beh_X: pd.DataFrame) -> pd.DataFrame:
    """Fig. 2: correlação de Spearman entre as 14 numéricas do comportamental (pares completos)."""
    return beh_X[BEH_NUMERIC].corr(method="spearman")


def strong_pairs(matrix: pd.DataFrame, threshold: float = 0.3) -> pd.DataFrame:
    """Pares distintos com |ρ| ≥ `threshold`, do mais forte ao mais fraco."""
    rows = []
    columns = list(matrix.columns)
    for i, first in enumerate(columns):
        for second in columns[i + 1 :]:
            rho = matrix.loc[first, second]
            if abs(rho) >= threshold:
                rows.append({"a": first, "b": second, "rho": rho})
    return pd.DataFrame(rows).sort_values("rho", key=np.abs, ascending=False, ignore_index=True)


# --- Figuras ----------------------------------------------------------------------------------


# Nomes curtos usados nos eixos da Fig. 2 (os mesmos da versão original do relatório).
SHORT_NAMES = {
    "serasa_tem_negativacao": "tem_negativacao",
    "serasa_contagem_negativacoes": "n_negativacoes",
    "serasa_socio_tem_negativacao": "socio_negativado",
    "esta_no_ifood": "no_ifood",
    "esta_no_google_maps": "no_google_maps",
}


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_age_figure(customers: pd.DataFrame, path) -> None:
    """Fig. 1: taxa de inadimplência por faixa de `idade_cnpj`, com a taxa geral tracejada."""
    plt = _pyplot()
    target = pd.to_numeric(customers["inadimplente"])
    rates = (
        pd.DataFrame(
            {
                "faixa": customers["idade_cnpj"].astype(str).str.replace(" ", ""),
                "meio": interval_midpoint(customers["idade_cnpj"]),
                "alvo": target,
            }
        )
        .groupby(["meio", "faixa"])["alvo"]
        .mean()
        .reset_index()
        .sort_values("meio")
    )
    figure, axis = plt.subplots(figsize=(3.5, 2.4))
    axis.bar(range(len(rates)), rates["alvo"] * 100, color="#4472c4")
    axis.axhline(target.mean() * 100, color="#c00000", linestyle="--", linewidth=1)
    axis.set_xticks(range(len(rates)), rates["faixa"], rotation=90, fontsize=5.5)
    axis.set_ylabel("Inadimplência (%)", fontsize=7)
    axis.set_xlabel("idade_cnpj (dias, faixa)", fontsize=7)
    axis.tick_params(axis="y", labelsize=6)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def save_spearman_figure(matrix: pd.DataFrame, path) -> None:
    """Fig. 2: mapa de calor; só os pares com |ρ| ≥ 0,3 recebem o valor (uma casa decimal)."""
    plt = _pyplot()
    names = [SHORT_NAMES.get(column, column) for column in matrix.columns]
    figure, axis = plt.subplots(figsize=(3.6, 3.3))
    image = axis.imshow(matrix.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    axis.set_xticks(range(len(matrix)), names, rotation=90, fontsize=6)
    axis.set_yticks(range(len(matrix)), names, fontsize=6)
    for i in range(len(matrix)):
        for j in range(len(matrix)):
            value = matrix.iat[i, j]
            if i != j and abs(value) >= 0.3:
                color = "white" if abs(value) >= 0.7 else "black"
                axis.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=4.5, color=color)
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("Spearman", fontsize=6)
    colorbar.ax.tick_params(labelsize=5.5)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def save_roc_figure(curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]], path) -> None:
    """Fig. 3: curvas ROC das previsões fora do fold, um painel quadrado por modelo."""
    plt = _pyplot()
    figure, axes = plt.subplots(1, len(curves), figsize=(6.4, 3.0), sharey=True)
    for axis, (title, models) in zip(np.atleast_1d(axes), curves.items(), strict=True):
        for label, (target, probabilities) in models.items():
            false_positive_rate, true_positive_rate, _ = roc_curve(target, probabilities)
            auc = roc_auc_score(target, probabilities)
            axis.plot(false_positive_rate, true_positive_rate, label=f"{label} ({auc:.3f})")
        axis.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=0.8)
        axis.set_aspect("equal")
        axis.set_title(title, fontsize=8)
        axis.set_xlabel("Taxa de falsos positivos", fontsize=7)
        axis.tick_params(labelsize=6)
        axis.legend(loc="lower right", fontsize=5.5)
    np.atleast_1d(axes)[0].set_ylabel("Taxa de verdadeiros positivos", fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


# --- Execução ---------------------------------------------------------------------------------


def _show(title: str, table: pd.DataFrame | pd.Series) -> None:
    print(f"\n== {title}")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(table.round(4).to_string())


def _save(name: str, table: pd.DataFrame | pd.Series) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / f"{PREFIX}{name}.csv")


def _progress(message: str, start: float) -> None:
    print(f"[{time.perf_counter() - start:6.0f}s] {message}", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeticoes", type=int, default=10, help="repetições dos 5 folds")
    parser.add_argument("--sem-busca", action="store_true", help="pula a busca aninhada (rápido)")
    args = parser.parse_args(argv)
    start = time.perf_counter()

    bases = load_bases()
    extra = extra_application_features(bases.customers)
    app_fixed = application_splits(bases.app_y)
    beh_fixed = behavioral_splits(bases.beh_y)
    app_repeated = repeated_splits(bases.app_y, n_repeats=args.repeticoes)
    beh_repeated = repeated_splits(bases.beh_y, n_repeats=args.repeticoes)
    app_ratio, beh_ratio = size_ratio(app_repeated), size_ratio(beh_repeated)
    _progress("bases carregadas", start)

    # Seção II: exploração.
    summary = exploration_summary(bases)
    print("\n== Exploração (agregados)")
    for key, value in summary.items():
        print(f"{key}: {value}")
    univariate = univariate_table(bases, extra)
    _show("Tabela I: ROC-AUC univariada", univariate)
    _save("table-1-univariate", univariate)
    cells = group_rates(bases.app_y, partner_age_cell(bases.app_X))
    _show("Multivariada: sócio negativado × idade do CNPJ", cells)
    _save("multivariate-partner-age", cells)
    spearman = spearman_matrix(bases.beh_X)
    _show("Fig. 2: pares com |ρ| ≥ 0,3", strong_pairs(spearman))
    _save("figure-2-spearman", spearman)
    serasa = ["idade_cnpj", "serasa_contagem_negativacoes", "serasa_socio_tem_negativacao"]
    application_spearman = bases.app_X[serasa].join(extra).corr(method="spearman")
    _show("Spearman na base de aplicação (3.000)", application_spearman)
    for first, second in (("valor_medio", "valor_mediano"), ("atraso_medio", "atraso_max")):
        same = (bases.beh_X[first] == bases.beh_X[second]).mean()
        print(f"Recorrentes com {first} igual a {second}: {same:.1%}")
    recurrent_capital = extra.iloc[bases.recurrent]["capital_social"].to_numpy()
    print(
        "Spearman idade × capital nos 662:",
        round(
            pd.Series(bases.beh_X["idade_cnpj"].to_numpy()).corr(
                pd.Series(recurrent_capital), method="spearman"
            ),
            4,
        ),
    )
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_spearman_figure(spearman, FIGURES_DIR / "spearman.png")
    save_age_figure(bases.customers, FIGURES_DIR / "idade-cnpj.png")
    _progress("exploração", start)

    # Tabelas II e III.
    algorithm_tables, repeated_scores = {}, {}
    for name, X, numeric, categorical, fixed, repeated, ratio, y in (
        ("aplicação", bases.app_X, APP_NUMERIC, APP_CATEGORICAL, app_fixed, app_repeated,
         app_ratio, bases.app_y),
        ("comportamental", bases.beh_X, BEH_NUMERIC, BEH_CATEGORICAL, beh_fixed, beh_repeated,
         beh_ratio, bases.beh_y),
    ):  # fmt: skip
        table, scores = compare_algorithms(
            X, y, numeric, categorical, fixed, repeated, search=not args.sem_busca
        )
        tests, friedman = pairwise_tests(scores, ratio)
        algorithm_tables[name], repeated_scores[name] = table, scores
        _show(f"Tabela II ({name})", table.drop(columns=["escolhas_por_fold"], errors="ignore"))
        if "escolhas_por_fold" in table:
            for _, row in table.iterrows():
                print(f"  {row['modelo']} por fold: {row['escolhas_por_fold']}")
                print(f"  {row['modelo']} na base inteira: {row['escolha_base_inteira']}")
        _show(f"Tabela III ({name}); Friedman p = {friedman:.4f}", tests)
        _save(f"table-2-{name}", table)
        _save(f"table-3-{name}", tests)
        _progress(f"tabelas II e III ({name})", start)
    print(f"Nível de Bonferroni (3 comparações): {bonferroni_alpha(3):.4f}")

    # Sensibilidade ao último pedido.
    sensitivity = {
        LABELS[model]: fold_aucs(
            model, bases.beh_X_all, bases.beh_y, beh_repeated, BEH_NUMERIC, BEH_CATEGORICAL
        ).mean()
        for model in MODEL_NAMES
    }
    _show("Sensibilidade: comportamental com o último pedido (repetida)", pd.Series(sensitivity))
    sensitivity_fixed = {
        LABELS[model]: fold_aucs(
            model, bases.beh_X_all, bases.beh_y, beh_fixed, BEH_NUMERIC, BEH_CATEGORICAL
        ).mean()
        for model in MODEL_NAMES
    }
    _show("Sensibilidade: com o último pedido (5 folds fixos)", pd.Series(sensitivity_fixed))
    _progress("sensibilidade", start)

    # Variantes de variáveis na aplicação (interação, faixas, capital, credores, protestos).
    app_scores = repeated_scores["aplicação"]
    with_cell = bases.app_X.assign(socio_x_idade=partner_age_cell(bases.app_X))
    with_bands = bases.app_X.assign(idade_faixa=bases.app_X["idade_cnpj"].map(lambda v: f"{v:g}"))
    with_extra = bases.app_X.join(extra)
    creditors = ["serasa_credores_observados", "serasa_segmentos_distintos"]
    no_age = [column for column in APP_NUMERIC if column != "idade_cnpj"]
    variants = {
        "rl_interacao": ("regressao_logistica", with_cell, APP_NUMERIC,
                         [*APP_CATEGORICAL, "socio_x_idade"]),
        "rl_idade_20_faixas": ("regressao_logistica", with_bands, no_age,
                               [*APP_CATEGORICAL, "idade_faixa"]),
        "rl_capital": ("regressao_logistica", with_extra, [*APP_NUMERIC, "capital_social"],
                       APP_CATEGORICAL),
        "rf_capital": ("random_forest", with_extra, [*APP_NUMERIC, "capital_social"],
                       APP_CATEGORICAL),
        "rl_credores": ("regressao_logistica", with_extra, [*APP_NUMERIC, *creditors],
                        APP_CATEGORICAL),
        "rf_credores": ("random_forest", with_extra, [*APP_NUMERIC, *creditors],
                        APP_CATEGORICAL),
        "rl_protestos": ("regressao_logistica", with_extra,
                         [*APP_NUMERIC, "serasa_contagem_protestos"], APP_CATEGORICAL),
        "rf_protestos": ("random_forest", with_extra,
                         [*APP_NUMERIC, "serasa_contagem_protestos"], APP_CATEGORICAL),
    }  # fmt: skip
    variant_scores = {
        "rl": app_scores["regressao_logistica"],
        "rf": app_scores["random_forest"],
    }
    for name, (model, X, numeric, categorical) in variants.items():
        variant_scores[name] = fold_aucs(model, X, bases.app_y, app_repeated, numeric, categorical)
    variant_table = comparisons_table(
        variant_scores,
        (
            ("RL + interação sócio × idade − RL", "rl_interacao", "rl"),
            ("RL com idade em 20 faixas − RL", "rl_idade_20_faixas", "rl"),
            ("RF − (RL + interação)", "rf", "rl_interacao"),
            ("RL + capital social − RL", "rl_capital", "rl"),
            ("RF + capital social − RF", "rf_capital", "rf"),
            ("RL + credores − RL", "rl_credores", "rl"),
            ("RF + credores − RF", "rf_credores", "rf"),
            ("RL + protestos − RL", "rl_protestos", "rl"),
            ("RF + protestos − RF", "rf_protestos", "rf"),
        ),
        app_ratio,
    )
    _show("Variantes de variáveis (aplicação, repetida)", variant_table)
    _save("feature-variants", variant_table)

    beh_scores = repeated_scores["comportamental"]
    only_mean_value = [
        c for c in BEH_NUMERIC if c not in ("valor_min", "valor_mediano", "valor_max")
    ]
    value_scores = {
        "completo": beh_scores["regressao_logistica"],
        "so_valor_medio": fold_aucs(
            "regressao_logistica", bases.beh_X, bases.beh_y, beh_repeated, only_mean_value,
            BEH_CATEGORICAL,
        ),
    }  # fmt: skip
    _show(
        "Comportamental: só o valor médio contra os quatro agregados de valor",
        comparisons_table(
            value_scores, (("só valor médio − completo", "so_valor_medio", "completo"),), beh_ratio
        ),
    )
    _progress("variantes de variáveis", start)

    # Tabela IV.
    history = history_versus_application(
        bases.app_X, bases.app_y, bases.beh_X, bases.beh_y, bases.recurrent, beh_repeated
    )
    for model in ("random_forest", "xgboost"):
        history[f"comportamental_{LABELS[model]}"] = beh_scores[model]
        history[f"aplicacao_{LABELS[model]}_662"] = fold_aucs(
            model, bases.beh_X, bases.beh_y, beh_repeated, APP_NUMERIC, APP_CATEGORICAL
        )
    history_table = comparisons_table(
        history,
        (
            ("com n_pedidos − RL de aplicação (662)", "comportamental", "aplicacao_rl_662"),
            ("com n_pedidos − RL de aplicação (3.000)", "comportamental", "aplicacao_rl_3000"),
            ("com n_pedidos − RF de aplicação (3.000)", "comportamental", "aplicacao_rf_3000"),
            ("empilhado − RF de aplicação (3.000)", "empilhado", "aplicacao_rf_3000"),
            ("empilhado − comportamental", "empilhado", "comportamental"),
            ("RF: comportamental − aplicação (662)", "comportamental_RF", "aplicacao_RF_662"),
            ("XGB: comportamental − aplicação (662)", "comportamental_XGB", "aplicacao_XGB_662"),
        ),
        beh_ratio,
    )
    _show("Tabela IV: histórico com n_pedidos (recorrentes, validação repetida)", history_table)
    _save("table-4-history", history_table)

    # Número de pedidos: quase constante, e quem tem menos pedidos pode ter parado de comprar
    # por causa do calote (informação posterior ao momento da previsão).
    order_counts = bases.beh_X["n_pedidos"].value_counts().sort_index()
    _show("Pedidos no histórico (sem o último) por cliente", order_counts)
    for count, size in order_counts.items():
        rate = bases.beh_y[(bases.beh_X["n_pedidos"] == count).to_numpy()].mean()
        if size >= SMALL_GROUP:
            print(f"  {count:g} pedido(s): taxa de inadimplência {rate:.1%}")
        else:
            side = "acima" if rate > bases.beh_y.mean() else "abaixo"
            print(f"  {count:g} pedido(s): grupo pequeno (< {SMALL_GROUP}), taxa {side} da média")
    without_count = [column for column in BEH_NUMERIC if column != "n_pedidos"]
    history["comportamental_sem_n_pedidos"] = fold_aucs(
        "regressao_logistica",
        bases.beh_X,
        bases.beh_y,
        beh_repeated,
        without_count,
        BEH_CATEGORICAL,
    )
    count_table = comparisons_table(
        history,
        (
            ("com n_pedidos − sem n_pedidos", "comportamental", "comportamental_sem_n_pedidos"),
            (
                "sem n_pedidos − RF de aplicação (3.000)",
                "comportamental_sem_n_pedidos",
                "aplicacao_rf_3000",
            ),
        ),
        beh_ratio,
    )
    _show("Comportamental sem o número de pedidos", count_table)
    _save("order-count", count_table)
    _progress("tabela IV", start)

    # Tabela V e Fig. 3 (previsões fora do fold, 5 folds fixos).
    curves: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    out_of_fold: dict[str, dict[str, np.ndarray]] = {}
    for name, X, y, numeric, categorical, folds in (
        ("aplicação", bases.app_X, bases.app_y, APP_NUMERIC, APP_CATEGORICAL, app_fixed),
        ("comportamental", bases.beh_X, bases.beh_y, BEH_NUMERIC, BEH_CATEGORICAL, beh_fixed),
    ):
        out_of_fold[name] = {
            model: out_of_fold_probabilities(model, X, y, folds, numeric, categorical)
            for model in MODEL_NAMES
        }
        curves[f"{name.capitalize()} ({len(y):,})".replace(",", ".")] = {
            {"regressao_logistica": "Reg. logística", "random_forest": "Random Forest",
             "xgboost": "XGBoost"}[model]: (y.to_numpy(), probabilities)
            for model, probabilities in out_of_fold[name].items()
        }  # fmt: skip
    save_roc_figure(curves, FIGURES_DIR / "roc-curves.png")
    pooled = pd.DataFrame(
        {
            name: {LABELS[m]: roc_auc_score(y, p) for m, p in models.items()}
            for (name, models), y in zip(
                out_of_fold.items(), (bases.app_y, bases.beh_y), strict=True
            )
        }
    )
    _show("Fig. 3: ROC-AUC das previsões reunidas (5 folds)", pooled)

    chosen = {
        "aplicação (RF)": (bases.app_y, out_of_fold["aplicação"]["random_forest"], 10),
        "comportamental (RL, com n_pedidos)": (
            bases.beh_y,
            out_of_fold["comportamental"]["regressao_logistica"],
            5,
        ),
    }
    diagnostics, groups = {}, {}
    for name, (y, probabilities, n_groups) in chosen.items():
        diagnostics[name] = score_diagnostics(y, probabilities)
        groups[name] = risk_groups(y, probabilities, n_groups)
        _show(f"Tabela V: grupos de risco, {name}", groups[name])
        _save(f"table-5-groups-{name.split()[0]}", groups[name])
    _show("Tabela V: diagnóstico", pd.DataFrame(diagnostics))
    _save("table-5-diagnostics", pd.DataFrame(diagnostics))
    _show(
        "Exemplo de política (aplicação, decis)",
        pd.Series(policy_example(groups["aplicação (RF)"])),
    )
    for name, table in groups.items():
        gap = (table["taxa_observada"] - table["taxa_prevista"]).abs().max()
        print(f"Maior diferença observada × prevista, {name}: {gap * 100:.1f} p.p.")
    for name, (y, probabilities, n_groups) in chosen.items():
        low, high = top_group_range(y, probabilities, n_groups)
        print(
            f"{name}: {len(np.unique(probabilities))} scores distintos; inadimplentes no grupo de "
            f"maior risco entre {low} e {high}, conforme o desempate"
        )
    _progress("tabela V", start)

    # Tabela VI.
    importance = forest_permutation_importance(
        bases.app_X, bases.app_y, app_fixed, APP_NUMERIC, APP_CATEGORICAL
    )
    coefficients = logistic_coefficients(
        bases.beh_X, bases.beh_y, BEH_NUMERIC, BEH_CATEGORICAL
    ).rename("RL comportamental com n_pedidos")
    _show("Tabela VI: importância por permutação (RF de aplicação)", importance)
    print("\n== Tabela VI: coeficientes padronizados (RL comportamental, com n_pedidos)")
    print(coefficients.round(6).to_string())
    _save("table-6-importance", importance)
    _save("table-6-coefficients", coefficients)
    _progress("tabela VI (fim)", start)


if __name__ == "__main__":
    main()

"""Estatísticas para comparar modelos e diagnosticar scores (relatório final).

As funções daqui não carregam dados: recebem ROC-AUCs por fold, alvos e probabilidades e devolvem
só agregados. Ficam separadas das análises (`credit_risk.report_analyses`) para poderem ser
testadas com números inventados.

Por que estas ferramentas:

- **Validação cruzada repetida** (5 folds × 10 repetições = 50 folds): com 662 clientes, uma única
  divisão em 5 folds dá uma estimativa que varia muito com a sorte do sorteio. Repetir com
  embaralhamentos diferentes estabiliza a média e dá folds suficientes para um teste de hipótese.
- **Teste t corrigido de Nadeau e Bengio (2003)**: os folds compartilham dados de treino, então as
  diferenças de ROC-AUC entre dois modelos não são independentes. O teste t comum subestima a
  variância e declara vencedores por acaso. A correção soma `n_teste / n_treino` ao `1/k`.
- **Friedman**: verifica se os postos de três ou mais modelos diferem nos folds. Ele trata os folds
  como independentes, então é otimista; serve só de triagem.
- **Bonferroni**: com três comparações por modelo, só conta como significativo `p < 0,05 / 3`.
- **Gini, KS e Brier**: as formas usuais de resumir um score no mercado de crédito. Gini e KS medem
  separação; Brier mede o erro das probabilidades (calibração e separação juntas).
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold

N_SPLITS = 5
N_REPEATS = 10
RANDOM_STATE = 42
ALPHA = 0.05

Folds = Sequence[tuple[np.ndarray, np.ndarray]]


def repeated_splits(
    target: pd.Series,
    *,
    n_splits: int = N_SPLITS,
    n_repeats: int = N_REPEATS,
    random_state: int = RANDOM_STATE,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Folds estratificados repetidos (posições de treino e validação), sempre os mesmos."""
    splitter = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )
    return tuple(splitter.split(np.zeros(len(target)), target))


def size_ratio(folds: Folds) -> float:
    """Razão média `n_teste / n_treino` dos folds (0,25 com 5 folds)."""
    test = np.mean([len(validation) for _, validation in folds])
    train = np.mean([len(training) for training, _ in folds])
    return float(test / train)


def corrected_ttest(differences: Sequence[float], ratio: float) -> tuple[float, float]:
    """Teste t pareado com a variância corrigida de Nadeau e Bengio.

    `t = d̄ / sqrt((1/k + ratio) · s²)`, em que `d̄` e `s²` são a média e a variância amostral das
    `k` diferenças e `ratio = n_teste / n_treino`. O p é bicaudal, da distribuição t com `k − 1`
    graus de liberdade. Devolve `(t, p)`.
    """
    values = np.asarray(differences, dtype="float64")
    _, _, t, p = _paired_statistics(values, ratio)
    return t, p


def _paired_statistics(values: np.ndarray, ratio: float) -> tuple[float, float, float, float]:
    """Devolve média, erro-padrão corrigido, t e p para as diferenças pareadas."""
    if values.ndim != 1 or values.size < 2:
        raise ValueError("O teste precisa de pelo menos duas diferenças.")
    if ratio < 0:
        raise ValueError("A razão n_teste / n_treino não pode ser negativa.")
    mean = float(values.mean())
    standard_error = float(np.sqrt((1 / values.size + ratio) * values.var(ddof=1)))
    if standard_error == 0:
        # Diferenças constantes: o erro-padrão é zero.
        t = 0.0 if mean == 0 else float(np.copysign(np.inf, mean))
    else:
        t = mean / standard_error
    p = float(2 * stats.t.sf(abs(t), df=values.size - 1))
    return mean, standard_error, t, p


def compare_paired(
    scores_a: Sequence[float], scores_b: Sequence[float], ratio: float
) -> dict[str, float]:
    """Compara dois modelos avaliados nos mesmos folds (a − b).

    Devolve a diferença média, o t e o p corrigidos, as vitórias de `a` (folds em que `a` teve
    ROC-AUC maior), o número de folds e o intervalo de confiança de 95% com a mesma correção.
    """
    a = np.asarray(scores_a, dtype="float64")
    b = np.asarray(scores_b, dtype="float64")
    if a.shape != b.shape:
        raise ValueError("Os dois modelos precisam ter sido avaliados nos mesmos folds.")
    differences = a - b
    mean, standard_error, t, p = _paired_statistics(differences, ratio)
    margin = standard_error * float(stats.t.ppf(1 - ALPHA / 2, df=differences.size - 1))
    return {
        "diferenca_media": mean,
        "t": t,
        "p": p,
        "vitorias": int((differences > 0).sum()),
        "folds": int(differences.size),
        "ic95_inferior": mean - margin,
        "ic95_superior": mean + margin,
    }


def friedman_p(*scores: Sequence[float]) -> float:
    """p do teste de Friedman para três ou mais modelos avaliados nos mesmos folds."""
    if len(scores) < 3:
        raise ValueError("O teste de Friedman compara pelo menos três modelos.")
    return float(stats.friedmanchisquare(*scores).pvalue)


def bonferroni_alpha(n_comparisons: int, alpha: float = ALPHA) -> float:
    """Nível de significância de cada comparação quando há `n_comparisons` comparações."""
    if n_comparisons < 1:
        raise ValueError("É preciso pelo menos uma comparação.")
    return alpha / n_comparisons


def ks_statistic(target: Sequence[int], scores: Sequence[float]) -> float:
    """KS: a maior distância entre as distribuições acumuladas do score dos dois grupos.

    É o mesmo que a maior diferença absoluta entre TPR e FPR ao longo da curva ROC.
    """
    false_positive_rate, true_positive_rate, _ = roc_curve(target, scores)
    return float(np.max(np.abs(true_positive_rate - false_positive_rate)))


def score_diagnostics(target: Sequence[int], probabilities: Sequence[float]) -> dict[str, float]:
    """ROC-AUC, Gini, KS, Brier e o Brier de referência (prever sempre a taxa geral)."""
    y = np.asarray(target)
    p = np.asarray(probabilities, dtype="float64")
    auc = roc_auc_score(y, p)
    rate = y.mean()
    return {
        "auc": float(auc),
        "gini": float(2 * auc - 1),
        "ks": ks_statistic(y, p),
        "brier": float(brier_score_loss(y, p)),
        "brier_referencia": float(rate * (1 - rate)),
    }


def risk_groups(
    target: Sequence[int], probabilities: Sequence[float], n_groups: int
) -> pd.DataFrame:
    """Divide os clientes em grupos de mesmo tamanho pelo score (1 = menor risco).

    Para cada grupo: clientes, inadimplentes, taxa observada e taxa prevista (média das
    probabilidades). Empates de score são desfeitos pela ordem, para os grupos terem o mesmo
    tamanho.
    """
    y = pd.Series(np.asarray(target), dtype="float64")
    p = pd.Series(np.asarray(probabilities, dtype="float64"))
    group = pd.qcut(p.rank(method="first"), n_groups, labels=range(1, n_groups + 1))
    table = pd.DataFrame({"grupo": group, "y": y, "p": p}).groupby("grupo", observed=True)
    return pd.DataFrame(
        {
            "clientes": table["y"].size(),
            "inadimplentes": table["y"].sum().astype(int),
            "taxa_observada": table["y"].mean(),
            "taxa_prevista": table["p"].mean(),
        }
    )


def univariate_auc(target: pd.Series, values: pd.Series) -> tuple[float, int]:
    """ROC-AUC de uma variável usada sozinha como score, ignorando os nulos.

    Abaixo de 0,5 a relação é inversa (mais da variável, menos risco); o que importa é a
    distância a 0,5. Devolve `(auc, clientes usados)`.
    """
    known = values.notna() & target.notna()
    return float(roc_auc_score(target[known], values[known])), int(known.sum())

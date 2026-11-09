"""Gráficos dos resumos agregados Serasa, sem ler clientes ou gravar arquivos."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.axes import Axes


def plot_serasa_default_rates(summary: pd.DataFrame, *, title: str) -> Axes:
    """Mostra taxas percentuais, suporte e referência geral do resumo recebido.

    Recebe uma tabela de summarize_serasa (exceto quality). O eixo mostra
    n=alvos válidos/clientes totais; asterisco e cor destacam suporte pequeno,
    conforme o limite definido antes da análise. Não exclui grupos pequenos.
    Grupos sem alvo válido ficam sem barra e com anotação explícita.
    Retorna Axes para personalização ou salvamento local pelo usuário.
    """
    required = {"customers", "valid_targets", "default_rate", "baseline_rate", "small_group"}
    if not isinstance(summary, pd.DataFrame) or not required.issubset(summary.columns):
        raise ValueError("O gráfico exige uma tabela agregada de taxas Serasa.")
    if not summary.columns.is_unique:
        raise ValueError("As colunas do resumo devem ter nomes únicos.")

    _, axes = plt.subplots(figsize=(max(7, len(summary) * 1.15), 5))
    axes.set_title(title, pad=30)
    axes.set_ylabel("Taxa de inadimplência (%)")
    axes.set_ylim(0, 110)
    if summary.empty:
        axes.text(0.5, 0.5, "Sem grupos para apresentar", ha="center", transform=axes.transAxes)
        axes.set_xticks([])
        return axes

    rates = summary["default_rate"].to_numpy(dtype=float) * 100
    colors = ["#D79932" if small else "#245B78" for small in summary["small_group"]]
    positions = np.arange(len(summary))
    axes.bar(positions, rates, color=colors)
    labels = []
    for position, (group, row) in enumerate(summary.iterrows()):
        name = " · ".join(map(str, group)) if isinstance(group, tuple) else str(group)
        # O matplotlib lê $...$ como fórmula; escapar mantém rótulos como "$$" literais.
        name = name.replace("$", r"\$")
        marker = " *" if row["small_group"] else ""
        labels.append(f"{name}{marker}\nn={row['valid_targets']}/{row['customers']}")
        rate = rates[position]
        text = "sem alvo válido" if np.isnan(rate) else f"{rate:.1f}%"
        axes.text(position, 2 if np.isnan(rate) else rate + 2, text, ha="center", fontsize=8)
    axes.set_xticks(positions, labels, rotation=25, ha="right")
    baselines = summary["baseline_rate"].dropna()
    if not baselines.empty:
        axes.axhline(
            baselines.iloc[0] * 100, color="#963D42", linestyle="--", label="Referência geral"
        )
        axes.legend(loc="lower left", bbox_to_anchor=(0, 1.01), borderaxespad=0, frameon=False)
    axes.set_xlabel("n = alvos válidos / clientes totais; * suporte pequeno")
    axes.figure.tight_layout()
    return axes

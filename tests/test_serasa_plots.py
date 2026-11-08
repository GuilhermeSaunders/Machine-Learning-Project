"""Verifica gráficos de taxas com resumos totalmente fictícios."""

import pandas as pd
import pytest
from matplotlib import pyplot as plt

from credit_risk.serasa_plots import plot_serasa_default_rates

plt.switch_backend("Agg")


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def make_summary():
    return pd.DataFrame(
        {
            "customers": [2, 3, 1],
            "valid_targets": [2, 2, 0],
            "default_rate": [0, 1, float("nan")],
            "baseline_rate": [0.5] * 3,
            "small_group": [False, True, True],
        },
        index=["Não", "Sim", "Ausente"],
    )


def test_plot_converts_rates_to_percent_and_shows_reference_and_support():
    axes = plot_serasa_default_rates(make_summary(), title="Exemplo fictício")

    assert axes.get_title() == "Exemplo fictício"
    assert axes.patches[0].get_height() == 0
    assert axes.patches[1].get_height() == 100
    assert list(axes.lines[0].get_ydata()) == [50, 50]
    assert "Sim *\nn=2/3" in [label.get_text() for label in axes.get_xticklabels()]
    assert "sem alvo válido" in [text.get_text() for text in axes.texts]
    assert axes.patches[0].get_facecolor() != axes.patches[1].get_facecolor()


def test_plot_accepts_dollar_signs_in_group_labels():
    # Faixas de preço do iFood ($, $$, $$$) não podem ser lidas como fórmula matemática.
    summary = make_summary()
    summary.index = ["$", "$$", "$$$"]

    axes = plot_serasa_default_rates(summary, title="Preço fictício")
    axes.figure.canvas.draw()

    labels = [label.get_text() for label in axes.get_xticklabels()]
    assert any(label.startswith(r"\$\$ *") for label in labels)


def test_plot_without_valid_targets_does_not_create_a_zero_reference():
    summary = make_summary()
    summary["default_rate"] = float("nan")
    summary["baseline_rate"] = float("nan")
    axes = plot_serasa_default_rates(summary, title="Sem alvo")

    assert not axes.lines
    assert all(text.get_text() == "sem alvo válido" for text in axes.texts)


def test_empty_summary_has_explicit_message():
    axes = plot_serasa_default_rates(make_summary().iloc[:0], title="Sem segmentos")

    assert axes.texts[0].get_text() == "Sem grupos para apresentar"


def test_invalid_summary_has_safe_error():
    with pytest.raises(ValueError, match="tabela agregada"):
        plot_serasa_default_rates(pd.DataFrame({"synthetic-secret": [1]}), title="Inválido")

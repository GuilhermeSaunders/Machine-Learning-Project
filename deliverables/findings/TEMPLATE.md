# NN — Título curto e específico do experimento

<!--
Como usar:
- Copie este arquivo para `NN-slug-do-experimento.md` nesta pasta (NN = próximo número livre, ex.: 03-baseline-logistic-application.md).
- Uma análise ou experimento por relatório. Meta: caber em ~1 página; apague as seções que não se aplicam.
- Escreva para quem não participou: o relatório deve fazer sentido sem abrir o notebook.
- Não inclua linhas de clientes nem dados identificáveis; só agregados (ver docs/data-handling.md).
- Figuras ficam em `figures/NN-slug/` e são referenciadas aqui.
-->

| | |
|---|---|
| **Autor(es)** | |
| **Data** | AAAA-MM-DD |
| **Etapa** | exploração · modelo de aplicação · modelo comportamental · política de crédito |
| **Status** | rascunho · concluído · descartado |
| **Notebook / commit** | `notebooks/...` · `abc1234` |

## Resultado em uma frase

<!-- A conclusão e a decisão, sem rodeios. Ex.: "XGBoost superou a regressão logística em 0,03 de ROC-AUC (0,74 vs 0,71) no modelo de aplicação; seguimos com ele." -->

## Pergunta e hipótese

<!-- O que queríamos descobrir e o que esperávamos encontrar, com o porquê. Escrever isto ANTES de olhar o resultado evita enviesar a análise. -->

- **Pergunta:**
- **Hipótese:**

## Setup

<!-- O suficiente para outra pessoa reproduzir. Para exploração, preencha só "Dados". -->

- **Dados:** arquivo(s) e hash, nº de linhas, filtros aplicados, nº de inadimplentes (taxa).
- **Variáveis:** quais entraram e quais transformações (ou link para a função em `src/credit_risk/`).
- **Modelo e hiperparâmetros:**
- **Validação:** estratégia (ex.: validação cruzada estratificada com 5 folds), proporção treino/teste, `random_state`.
- **Métrica:** ROC-AUC (sempre reportar a média e o desvio entre folds, não um número isolado).
- **Referência de comparação (baseline):**

## Resultados

<!-- Uma tabela e, no máximo, 1-2 figuras que sustentam a conclusão. Cada figura com título, eixos e uma legenda que diga o que observar. -->

| Variante | ROC-AUC (média ± desvio) | Observação |
|---|---|---|
| Baseline | | |
| Este experimento | | |

![Legenda: o que observar neste gráfico](figures/NN-slug/figure.png)

## Análise

<!-- Interpretação, não repetição da tabela. Respondeu à hipótese? O que surpreendeu? Por que achamos que aconteceu? -->

## Limitações e riscos

<!-- Seja honesto. Considere: vazamento de dados (alguma variável usa informação posterior ao cadastro/decisão?), overfitting, categorias raras, tamanho da amostra, diferença do desempenho entre treino e validação. -->

## Decisão e próximos passos

<!-- O que muda por causa deste resultado? Quem faz o quê. -->

- [ ]

## Como reproduzir

```bash
# comando ou ordem de execução dos notebooks; mencione dependências de data/processed/
```

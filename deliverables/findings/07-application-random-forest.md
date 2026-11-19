# 07 — Random Forest para o modelo de aplicação

| | |
|---|---|
| **Autor(es)** | Matheus Menezes |
| **Data** | 2026-11-19 |
| **Etapa** | modelo de aplicação |
| **Status** | rascunho |
| **Notebook / commit** | `notebooks/06-application-random-forest.ipynb` · branch `matheus/application-forest` |

## Resultado em uma frase

A Random Forest atingiu **ROC-AUC de 0,763324 ± 0,029746** em cinco folds estratificados, usando 3.000 registros; **[PENDENTE — SCRUM-29: informar a diferença de ROC-AUC para a regressão logística e a escolha final do modelo após a comparação nos mesmos folds]**.

## Pergunta e hipótese

- **Pergunta:** a Random Forest ordena o risco de inadimplência de clientes novos melhor que a regressão logística?
- **Hipótese:** as árvores podem capturar relações não lineares e interações entre as variáveis, melhorando a ROC-AUC de validação com as mesmas entradas e os mesmos folds.

## Setup

- **Dados:** `data/raw/clientes.csv`; SHA-256: `252423906c7ef1f8b5de13ed9677f176fd28b190a4382988f99397d722709587`. Foram avaliados **3.000 registros**, com **940 inadimplentes (31,33%)**. O alvo é `inadimplente` (`1` para sim). A preparação usa todos os registros da base válida. O carregador procura `customers.csv` e depois `clientes.csv` em `data/raw/`.
- **Variáveis:** dez entradas da base compartilhada: idade do CNPJ, segmento, fonte, natureza jurídica, presença e contagem de negativações, sócio negativado, presença no iFood, presença no Google Maps e faixa de quantidade de avaliações no Maps. A idade do CNPJ usa o ponto médio de faixas fechadas e o limite conhecido de faixas abertas. A mediana preenche ausências numéricas. A codificação one-hot agrupa categorias de cadastro com menos de 30 ocorrências no treino e preserva as faixas do Maps, incluindo `Ausente`. Essas transformações são ajustadas apenas no treino de cada fold.
- **Modelo e hiperparâmetros:** Random Forest com 200 árvores, mínimo de cinco amostras por folha, `max_features="sqrt"` e `random_state=42`. O tamanho mínimo da folha limita partições com poucos exemplos. Os parâmetros foram definidos antes da avaliação, sem ajuste pelos scores de validação.
- **Validação:** validação cruzada estratificada com cinco folds, embaralhamento e `random_state=42`; cerca de 80% para treino e 20% para validação em cada rodada.
- **Métrica:** ROC-AUC calculada com as probabilidades de inadimplência na validação de cada fold, reportada como média ± desvio padrão populacional (`ddof=0`).
- **Referência de comparação (baseline):** regressão logística de Lucas. **[PENDENTE — SCRUM-29: conectar o pipeline completo e avaliá-lo no mesmo CSV, com as mesmas dez variáveis e divisões]**.

## Resultados

| Variante | ROC-AUC (média ± desvio) | Observação |
|---|---|---|
| Baseline — regressão logística | **[PENDENTE — SCRUM-29: média ± desvio]** | Aguardando integração e avaliação do baseline de Lucas |
| Este experimento — Random Forest | **0,763324 ± 0,029746** | Executada nos 3.000 registros |

As ROC-AUC da Random Forest nos folds 1 a 5 foram, respectivamente: **0,759760; 0,775053; 0,795013; 0,708215; 0,778578**.

**[PENDENTE — SCRUM-29: registrar a ROC-AUC da regressão logística em cada fold, calcular as diferenças por fold (floresta − regressão) e a diferença entre as médias]**.

A curva ROC apresentada na execução reúne as previsões das partes de validação: cada registro contribui com uma previsão produzida quando estava fora do treino. A média da tabela é calculada separadamente entre os folds e não representa a ROC-AUC de todas as previsões reunidas.

**[PENDENTE — SCRUM-29: gerar e inserir a figura `figures/07-application-random-forest/roc-comparison.png`, com título “Curvas ROC das previsões de validação”, eixo horizontal “Taxa de falsos positivos”, eixo vertical “Taxa de verdadeiros positivos” e legenda indicando a comparação dos modelos com a referência aleatória]**.

## Análise

A Random Forest apresentou ROC-AUC superior à referência aleatória de 0,5 nos cinco folds, indicando capacidade de ordenar o risco de inadimplência dentro da base avaliada. O maior resultado ocorreu no fold 3 e o menor no fold 4. Essa variação reforça a necessidade de observar todas as divisões, além da média.

A hipótese de superioridade sobre a regressão logística permanece em aberto, pois o baseline não estava conectado na execução apresentada.

**[PENDENTE — SCRUM-29: comparar as diferenças por fold, informar em quantas divisões cada modelo obteve maior ROC-AUC e verificar se a vantagem se repete ou está concentrada em uma única divisão]**.

## Limitações e riscos

A validação cruzada mede o desempenho dentro da base disponível. As variáveis foram escolhidas a partir de explorações dessa mesma base, e os resultados não medem o desempenho em uma amostra independente.

A ROC-AUC avalia a ordenação do risco ao longo dos limiares: não representa percentual de acertos, não demonstra calibração das probabilidades e não define um limiar de decisão. O desvio padrão descreve a dispersão entre folds; não é um intervalo de confiança nem comprova, isoladamente, diferença estatística entre modelos.

Os hiperparâmetros foram fixados antes da avaliação, sem busca de configurações. A comparação e a escolha final dependem da SCRUM-29. Caso a escolha seja feita com esses mesmos folds, o desempenho reportado continuará sendo o da validação usada na seleção, sem avaliação independente posterior.

## Decisão e próximos passos

A escolha final do modelo permanece pendente da comparação com a regressão logística.

- [ ] **[PENDENTE — SCRUM-29: integração]** Lucas disponibiliza o pipeline completo da regressão logística; Matheus importa a função na seção **Modelos avaliados** do notebook e substitui `baseline_pipeline = None` pela chamada correspondente, incluindo o pré-processamento.
- [ ] **[PENDENTE — SCRUM-29: execução comparativa]** Matheus confere o SHA-256 e executa todas as células, avaliando os dois pipelines no mesmo CSV, com as mesmas dez variáveis e divisões. Registrar a ROC-AUC por fold, a média e o desvio de cada modelo, além das diferenças por fold e entre as médias.
- [ ] **[PENDENTE — SCRUM-29: análise e escolha]** Matheus e Lucas definem o modelo e justificam a escolha considerando a diferença de ROC-AUC, sua consistência entre folds, a variabilidade e a simplicidade de interpretação. Completar os resultados, a análise e o resultado em uma frase.
- [ ] **[PENDENTE — SCRUM-29: figura]** Matheus salva o gráfico comparativo em `deliverables/findings/figures/07-application-random-forest/roc-comparison.png` e inclui a figura no relatório.
- [ ] **[PENDENTE — SCRUM-29: fechamento]** Matheus registra a data e a versão do código da execução comparativa, atualiza o status, salva o notebook sem saídas e inclui no último commit a integração, o relatório concluído e a figura.

## Como reproduzir

```bash
# Na raiz do projeto, com o CSV original em data/raw/:
uv run --locked jupyter lab

# Abrir notebooks/06-application-random-forest.ipynb.
# Conferir o arquivo e seu SHA-256 e executar as células em ordem.
# O notebook gera a curva ROC da Random Forest.

# Para obter as métricas da Random Forest no terminal:
uv run --locked python -m credit_risk.application_forest

# [PENDENTE — SCRUM-29]
# Após conectar o baseline, repetir a execução completa do notebook
# para produzir a comparação e concluir o relatório.
```
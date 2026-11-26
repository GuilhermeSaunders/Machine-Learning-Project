# 07 — Random Forest para o modelo de aplicação

| | |
|---|---|
| **Autor(es)** | Matheus Menezes |
| **Data** | 2026-11-19 |
| **Etapa** | modelo de aplicação |
| **Status** | concluído |
| **Notebook / commit** | `notebooks/06-application-random-forest.ipynb` · branch `matheus/application-forest` · commit `2cd2650` (execução de 2026-11-26) |

## Resultado em uma frase

A Random Forest atingiu **ROC-AUC de 0,763324 ± 0,029746** em cinco folds estratificados, usando 3.000 registros, cerca de 0,020 acima da regressão logística (0,743488 ± 0,028615) e à frente dela nos cinco folds; por isso, **a Random Forest é o modelo escolhido para a aplicação**, com a ressalva de que o ganho é moderado e o modelo é menos interpretável.

## Pergunta e hipótese

- **Pergunta:** a Random Forest ordena o risco de inadimplência de clientes novos melhor que a regressão logística?
- **Hipótese:** as árvores podem capturar relações não lineares e interações entre as variáveis, melhorando a ROC-AUC de validação com as mesmas entradas e os mesmos folds.

## Setup

- **Dados:** `data/raw/clientes.csv`; SHA-256: `252423906c7ef1f8b5de13ed9677f176fd28b190a4382988f99397d722709587`. Foram avaliados **3.000 registros**, com **940 inadimplentes (31,33%)**. O alvo é `inadimplente` (`1` para sim). A preparação usa todos os registros da base válida. O carregador procura `customers.csv` e depois `clientes.csv` em `data/raw/`.
  - **Atenção ao hash:** a execução comparativa de 2026-11-26 (regressão logística, figura e tabela por fold) usou um `clientes.csv` com SHA-256 `8a324a7996331ae6c2b6bf228dc09d7deeca8c41203417a107a7e2e0bda0ee28`, diferente do hash oficial em `docs/data-handling.md`. As ROC-AUC da Random Forest dessa execução coincidiram com as da primeira, feita com o hash acima, o que indica o mesmo conteúdo, mas a equivalência entre os dois arquivos ainda precisa ser confirmada pelo time.
- **Variáveis:** dez entradas da base compartilhada: idade do CNPJ, segmento, fonte, natureza jurídica, presença e contagem de negativações, sócio negativado, presença no iFood, presença no Google Maps e faixa de quantidade de avaliações no Maps. A idade do CNPJ usa o ponto médio de faixas fechadas e o limite conhecido de faixas abertas. A mediana preenche ausências numéricas. A codificação one-hot agrupa categorias de cadastro com menos de 30 ocorrências no treino e preserva as faixas do Maps, incluindo `Ausente`. Essas transformações são ajustadas apenas no treino de cada fold.
- **Modelo e hiperparâmetros:** Random Forest com 200 árvores, mínimo de cinco amostras por folha, `max_features="sqrt"` e `random_state=42`. O tamanho mínimo da folha limita partições com poucos exemplos. Os parâmetros foram definidos antes da avaliação, sem ajuste pelos scores de validação.
- **Validação:** validação cruzada estratificada com cinco folds, embaralhamento e `random_state=42`; cerca de 80% para treino e 20% para validação em cada rodada.
- **Métrica:** ROC-AUC calculada com as probabilidades de inadimplência na validação de cada fold, reportada como média ± desvio padrão populacional (`ddof=0`).
- **Referência de comparação (baseline):** regressão logística da SCRUM-29 (`credit_risk.application_baseline`, relatório 08), com as mesmas dez variáveis e os mesmos folds (`application_splits`, cinco folds, `random_state=42`). A regressão logística usa imputação, agrupamento de categorias raras, one-hot e padronização dentro do `Pipeline`, com `C=1` e sem busca de hiperparâmetros.

## Resultados

| Variante | ROC-AUC (média ± desvio) | Observação |
|---|---|---|
| Baseline — regressão logística | 0,743488 ± 0,028615 | Mesmos folds e variáveis; reexecutada no notebook |
| Este experimento — Random Forest | **0,763324 ± 0,029746** | Executada nos 3.000 registros |

ROC-AUC por fold e diferença entre os modelos:

| Fold | Regressão logística | Random Forest | Diferença (floresta − regressão) |
|---|---|---|---|
| 1 | 0,739994 | 0,759760 | +0,019766 |
| 2 | 0,756991 | 0,775053 | +0,018062 |
| 3 | 0,774382 | 0,795013 | +0,020631 |
| 4 | 0,690566 | 0,708215 | +0,017649 |
| 5 | 0,755506 | 0,778578 | +0,023071 |
| **Média ± desvio** | **0,743488 ± 0,028615** | **0,763324 ± 0,029746** | **+0,019836** |

A diferença entre as médias é de cerca de 0,020. Os números acima foram obtidos na execução do notebook, e a regressão logística reproduz o resultado do relatório 08.

A curva ROC apresentada na execução reúne as previsões das partes de validação: cada registro contribui com uma previsão produzida quando estava fora do treino. A média da tabela é calculada separadamente entre os folds e não representa a ROC-AUC de todas as previsões reunidas.

![Curvas ROC das previsões de validação: regressão logística, Random Forest e referência aleatória](figures/07-application-random-forest/roc-comparison.png)

## Análise

A Random Forest apresentou ROC-AUC superior à referência aleatória de 0,5 nos cinco folds, indicando capacidade de ordenar o risco de inadimplência dentro da base avaliada. O maior resultado ocorreu no fold 3 e o menor no fold 4. Essa variação reforça a necessidade de observar todas as divisões, além da média.

A hipótese de superioridade sobre a regressão logística foi confirmada na base avaliada: a Random Forest teve a maior ROC-AUC nos cinco folds, e a regressão logística em nenhum. A vantagem varia pouco entre as divisões, de +0,018 a +0,023, e não está concentrada em um único fold.

A diferença entre as médias (≈ 0,020) é menor que o desvio entre folds (≈ 0,029 a 0,030), e isso, isoladamente, não bastaria para apontar um vencedor. A comparação fold a fold muda a leitura: os dois modelos ficam mais baixos no fold 4 e mais altos no fold 3, ou seja, a dificuldade de cada divisão afeta os dois de forma parecida, e a diferença entre eles é estável. Por isso a vantagem não parece resultado de uma divisão favorável.

Um ganho de cerca de 0,02 de ROC-AUC é moderado. Em termos práticos, a floresta ordena melhor os pares "inadimplente × adimplente", mas não muda de forma radical a qualidade da ordenação. Isso é um ponto a favor da regressão logística, que é mais simples de explicar e de justificar para a Praso.

## Limitações e riscos

A validação cruzada mede o desempenho dentro da base disponível. As variáveis foram escolhidas a partir de explorações dessa mesma base, e os resultados não medem o desempenho em uma amostra independente.

A ROC-AUC avalia a ordenação do risco ao longo dos limiares: não representa percentual de acertos, não demonstra calibração das probabilidades e não define um limiar de decisão. O desvio padrão descreve a dispersão entre folds; não é um intervalo de confiança nem comprova, isoladamente, diferença estatística entre modelos.

Os hiperparâmetros foram fixados antes da avaliação, sem busca de configurações. A escolha do modelo usa os mesmos folds em que o desempenho foi medido, então o resultado reportado é o da validação usada na seleção, sem avaliação independente posterior. Os folds também compartilham dados de treino entre si, de modo que "a floresta ganhou em 5 de 5" não é um teste estatístico formal.

## Decisão e próximos passos

**Decisão: usar a Random Forest como modelo de aplicação.** Justificativa:

- ela teve ROC-AUC maior que a regressão logística nos cinco folds (média 0,763 contra 0,743);
- a vantagem é consistente entre os folds, e não depende de uma única divisão;
- o desvio entre folds é praticamente o mesmo nos dois modelos (≈ 0,03), então ela não é mais instável;
- a métrica que define o projeto é a ROC-AUC, e o critério combinado de desempate (preferir o modelo mais simples) só vale quando a diferença está dentro do ruído, o que não é o caso aqui.

O custo da escolha é a interpretabilidade: a regressão logística explica o efeito de cada variável de forma direta, e a floresta, não. Se a Praso exigir justificar cada decisão de crédito, vale reavaliar a regressão logística, já que a perda é de cerca de 0,02 de ROC-AUC. O XGBoost ainda não foi avaliado; se entrar na comparação, a escolha final deve ser revista com os mesmos folds.

- [x] Obter a ROC-AUC da regressão logística nos mesmos folds (relatório 08, SCRUM-29) e comparar com a Random Forest.
- [x] Analisar as diferenças por fold e registrar a escolha do modelo.
- [x] Integrar o baseline da SCRUM-29 ao notebook (`build_baseline_pipeline()`) e fazer o notebook salvar a figura.
- [x] Executar o notebook com o CSV original, conferir o SHA-256 e verificar que as médias e as diferenças por fold reproduzem o relatório (execução de 2026-11-26).
- [x] Gerar a figura comparativa das curvas ROC e incluí-la no relatório.
- [x] Registrar a versão do código da execução (commit `2cd2650`), atualizar o status para "concluído" e conferir que o notebook foi commitado sem saídas.

## Como reproduzir

```bash
# Na raiz do projeto, com o CSV original em data/raw/:
uv run --locked jupyter lab

# Abrir notebooks/06-application-random-forest.ipynb.
# Conferir o arquivo e seu SHA-256 e executar as células em ordem.
# O notebook compara a regressão logística e a Random Forest nos mesmos folds
# e salva figures/07-application-random-forest/roc-comparison.png.

# Para obter as métricas da Random Forest no terminal:
uv run --locked python -m credit_risk.application_forest

# Para obter as métricas da regressão logística (SCRUM-29, branch scrum-29):
uv run python -m credit_risk.application_baseline

# Executar o notebook inteiro com o CSV original para gerar a figura.
```
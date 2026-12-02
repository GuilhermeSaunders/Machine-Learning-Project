# 07 — Random Forest e XGBoost para o modelo de aplicação

| | |
|---|---|
| **Autor(es)** | Matheus Menezes |
| **Execução inicial** | 2026-11-19 |
| **Execução comparativa** | 2026-11-26 |
| **Data da execução final com a base oficial** | 2026-11-27 |
| **SHA-256 da execução final** | `252423906c7ef1f8b5de13ed9677f176fd28b190a4382988f99397d722709587` |
| **Etapa** | modelo de aplicação |
| **Status** | Concluído. Comparação reproduzida com a base oficial. |
| **Notebook / commit** | `notebooks/06-application-random-forest.ipynb` · branch `matheus/application-forest` · commit `50a03c5` (referência da rodada histórica de 26/11; reexecução final no mesmo notebook em 27/11) |

> **Atualização (01/12/2026):** o relatório final usa a Random Forest de `modeling.py` (500 árvores, folha mínima de 5), a mesma do controle "pipeline comum, 500 árvores" deste relatório, e os números da validação repetida (10 repetições de 5 folds). A versão final da comparação, com o código que a reproduz, está no [relatório 09](09-report-reproduction.md).

## Resultado em uma frase

A Random Forest (**0,763324 ± 0,029746**) e o XGBoost (**0,764669 ± 0,026224**) superaram a regressão logística (0,743488 ± 0,028615) em cerca de 0,020 de ROC-AUC, nos cinco folds estratificados e nos mesmos 3.000 registros, mas ficaram praticamente empatados entre si (diferença média de 0,001345, com o vencedor mudando de fold para fold); pelo critério de preferir o modelo mais simples em caso de empate, **a Random Forest continua sendo o modelo escolhido para a aplicação**, com o XGBoost como alternativa equivalente.

## Pergunta e hipótese

- **Pergunta:** os algoritmos baseados em árvores (Random Forest e XGBoost) ordenam o risco de inadimplência de clientes novos melhor que a regressão logística? E qual dos dois se sai melhor?
- **Hipótese:** as árvores podem capturar relações não lineares e interações entre as variáveis, melhorando a ROC-AUC de validação com as mesmas entradas e os mesmos folds. Não há expectativa prévia de que um dos dois algoritmos de árvores supere o outro.

## Setup

- **Dados:** `data/raw/clientes.csv`; SHA-256: `252423906c7ef1f8b5de13ed9677f176fd28b190a4382988f99397d722709587`. Foram avaliados **3.000 registros**, com **940 inadimplentes (31,33%)**. O alvo é `inadimplente` (`1` para sim). A preparação usa todos os registros da base válida. O carregador procura `customers.csv` e depois `clientes.csv` em `data/raw/`.
  - **Atenção ao hash:** a execução comparativa de 2026-11-26 (regressão logística, XGBoost, figura e tabela por fold) usou um `clientes.csv` com SHA-256 `8a324a7996331ae6c2b6bf228dc09d7deeca8c41203417a107a7e2e0bda0ee28`, diferente do hash oficial em `docs/data-handling.md`. A primeira execução usou o hash oficial. A ROC-AUC da Random Forest coincidiu entre as rodadas, mas a equivalência dos arquivos e a origem da divergência continuam sem confirmação.
- **Variáveis:** dez entradas da base compartilhada: idade do CNPJ, segmento, fonte, natureza jurídica, presença e contagem de negativações, sócio negativado, presença no iFood, presença no Google Maps e faixa de quantidade de avaliações no Maps. A idade do CNPJ usa o ponto médio de faixas fechadas e o limite conhecido de faixas abertas. A mediana preenche ausências numéricas. A codificação one-hot agrupa categorias de cadastro com menos de 30 ocorrências no treino e preserva as faixas do Maps, incluindo `Ausente`. Essas transformações são ajustadas apenas no treino de cada fold.
- **Modelo e hiperparâmetros:** Random Forest com 200 árvores, mínimo de cinco amostras por folha, `max_features="sqrt"` e `random_state=42`. O tamanho mínimo da folha limita partições com poucos exemplos. Os parâmetros foram definidos antes da avaliação, sem ajuste pelos scores de validação.
- **XGBoost** (`credit_risk.application_xgboost`, que reusa `build_pipeline("xgboost", ...)` de `credit_risk.modeling`): 300 árvores, profundidade máxima 3, `learning_rate=0.05`, `min_child_weight=5`, `subsample=0.8`, `colsample_bytree=0.8` e `random_state=42`, também fixados antes da avaliação e sem busca. O pré-processamento difere do da Random Forest: as variáveis numéricas entram com os nulos, que o XGBoost trata sozinho (sem imputação pela mediana), e as categóricas têm as raras (menos de 30 clientes no treino) agrupadas, os nulos viram "ausente" e o resultado é codificado em one-hot. Tudo é ajustado só no treino de cada fold.
- **Validação:** validação cruzada estratificada com cinco folds, embaralhamento e `random_state=42`; cerca de 80% para treino e 20% para validação em cada rodada.
- **Métrica:** ROC-AUC calculada com as probabilidades de inadimplência na validação de cada fold, reportada como média ± desvio padrão populacional (`ddof=0`).
- **Referência de comparação (baseline):** regressão logística da SCRUM-29 (`credit_risk.application_baseline`, relatório 08), com as mesmas dez variáveis e os mesmos folds (`application_splits`, cinco folds, `random_state=42`). A regressão logística usa imputação, agrupamento de categorias raras, one-hot e padronização dentro do `Pipeline`, com `C=1` e sem busca de hiperparâmetros.

## Resultados

A execução de 27/11 com o CSV oficial sustenta as tabelas e a figura abaixo. A Random Forest superou a regressão logística em todos os folds. O XGBoost teve a maior média por 0,001345 de ROC-AUC, com a vantagem alternando entre os folds. Os controles da floresta apresentaram resultados próximos da configuração original.

| Variante | ROC-AUC (média ± desvio) | Observação |
|---|---|---|
| Baseline — regressão logística | 0,743488 ± 0,028615 | Mesmos folds e variáveis; reexecutada no notebook |
| Este experimento — Random Forest | **0,763324 ± 0,029746** | Executada nos 3.000 registros |
| Este experimento — XGBoost | **0,764669 ± 0,026224** | Mesmos registros, folds e variáveis |

ROC-AUC por fold:

| Fold | Regressão logística | Random Forest | XGBoost |
|---|---|---|---|
| 1 | 0,739994 | 0,759760 | 0,750852 |
| 2 | 0,756991 | 0,775053 | 0,781908 |
| 3 | 0,774382 | 0,795013 | 0,787421 |
| 4 | 0,690566 | 0,708215 | 0,719254 |
| 5 | 0,755506 | 0,778578 | 0,783910 |
| **Média ± desvio** | **0,743488 ± 0,028615** | **0,763324 ± 0,029746** | **0,764669 ± 0,026224** |

Diferença por fold entre os modelos:

| Fold | Floresta − regressão | XGBoost − regressão | XGBoost − floresta |
|---|---|---|---|
| 1 | +0,019766 | +0,010858 | −0,008908 |
| 2 | +0,018062 | +0,024917 | +0,006856 |
| 3 | +0,020631 | +0,013040 | −0,007591 |
| 4 | +0,017649 | +0,028687 | +0,011039 |
| 5 | +0,023071 | +0,028403 | +0,005332 |
| **Média** | **+0,019836** | **+0,021181** | **+0,001345** |

Os dois modelos de árvores ficam cerca de 0,020 acima da regressão logística. Entre si, a diferença média é de 0,001. Os números acima foram obtidos na execução do notebook, e a regressão logística reproduz o resultado do relatório 08.

A curva ROC apresentada na execução reúne as previsões das partes de validação: cada registro contribui com uma previsão produzida quando estava fora do treino. A média da tabela é calculada separadamente entre os folds e não representa a ROC-AUC de todas as previsões reunidas.

![Curvas ROC das previsões de validação: regressão logística, Random Forest, XGBoost e referência aleatória](figures/07-application-random-forest/roc-comparison.png)

Controles da Random Forest nos mesmos folds:

| Fold | Pipeline comum, 500 árvores | Pipeline comum, 200 árvores | Diferença comum − original (200) |
|---|---|---|---|
| 1 | 0,758676 | 0,759760 | 0,000000 |
| 2 | 0,777583 | 0,776770 | +0,001717 |
| 3 | 0,796123 | 0,796381 | +0,001369 |
| 4 | 0,708680 | 0,708215 | 0,000000 |
| 5 | 0,779572 | 0,779830 | +0,001252 |
| **Média ± desvio** | **0,764127 ± 0,030158** | **0,764191 ± 0,030305** | — |

## Análise

A Random Forest apresentou ROC-AUC superior à referência aleatória de 0,5 nos cinco folds, indicando capacidade de ordenar o risco de inadimplência dentro da base avaliada. O maior resultado ocorreu no fold 3 e o menor no fold 4. Essa variação reforça a necessidade de observar todas as divisões, além da média.

A hipótese de superioridade sobre a regressão logística foi confirmada na base avaliada: a Random Forest superou a regressão logística nos cinco folds. A vantagem varia pouco entre as divisões, de +0,017649 a +0,023071, e não está concentrada em um único fold.

A diferença entre as médias (≈ 0,020) é menor que o desvio entre folds (≈ 0,029 a 0,030), e isso, isoladamente, não bastaria para apontar um vencedor. A comparação fold a fold muda a leitura: os dois modelos ficam mais baixos no fold 4 e mais altos no fold 3, ou seja, a dificuldade de cada divisão afeta os dois de forma parecida, e a diferença entre eles é estável. Por isso a vantagem não parece resultado de uma divisão favorável.

Um ganho de cerca de 0,02 de ROC-AUC é moderado. Em termos práticos, a floresta ordena melhor os pares "inadimplente × adimplente", mas não muda de forma radical a qualidade da ordenação. Isso é um ponto a favor da regressão logística, que é mais simples de explicar e de justificar para a Praso.

**XGBoost.** Ele também superou a regressão logística nos cinco folds, com diferenças de +0,010858 a +0,028687 e média de +0,021. A vantagem sobre a regressão é, portanto, consistente nos dois algoritmos de árvores.

**Random Forest × XGBoost: empate prático.** A diferença entre as médias é de 0,001345 (0,764669 contra 0,763324), muito abaixo do desvio entre folds (≈ 0,026 a 0,030). Fold a fold, o sinal muda: o XGBoost ganha em 3 folds (2, 4 e 5) e perde em 2 (1 e 3), com diferenças de −0,008908 a +0,011039. Diferente do que ocorre contra a regressão logística, aqui não há vantagem que se repita em todas as divisões. O XGBoost tem o menor desvio entre folds (0,0262 contra 0,0297), mas essa diferença de dispersão também é pequena para sustentar uma conclusão com cinco folds.

Há um fator que atrapalha a comparação limpa entre os dois: eles não usam o mesmo pré-processamento (a floresta imputa as numéricas pela mediana, e o XGBoost recebe os nulos e decide para que lado enviá-los). A diferença entre eles mistura algoritmo e tratamento dos dados. Com 200 árvores e o mesmo classificador, o pré-processamento comum elevou a ROC-AUC média em cerca de 0,00087: houve ganho em três folds e empate em dois. A configuração comum de 500 árvores também ficou próxima. Os controles sugerem que a escolha da floresta é pouco sensível às configurações testadas, sem isolar toda a diferença entre Random Forest e XGBoost.

## Limitações e riscos

A avaliação geral de aplicação usa uma população diferente da comportamental, que exige
pelo menos dois pedidos por cliente. Para comparar as abordagens, use a análise do
[relatório 06](06-behavioral-models.md), que avalia os modelos na mesma população.

A validação cruzada mede o desempenho dentro da base disponível. As variáveis foram escolhidas a partir de explorações dessa mesma base, e os resultados não medem o desempenho em uma amostra independente.

A ROC-AUC avalia a ordenação do risco ao longo dos limiares: não representa percentual de acertos, não demonstra calibração das probabilidades e não define um limiar de decisão. O desvio padrão descreve a dispersão entre folds; não é um intervalo de confiança nem comprova, isoladamente, diferença estatística entre modelos.

Os hiperparâmetros foram fixados antes da avaliação, sem busca de configurações. A escolha do modelo usa os mesmos folds em que o desempenho foi medido, então o resultado reportado é o da validação usada na seleção, sem avaliação independente posterior. Os folds também compartilham dados de treino entre si, de modo que "a floresta ganhou em 5 de 5" não é um teste estatístico formal. Com três modelos comparados nos mesmos folds, também aumenta a chance de que a diferença entre dois deles seja fruto do acaso, o que reforça a leitura do empate entre Random Forest e XGBoost.

## Decisão e próximos passos

**Decisão: usar um modelo de árvores no lugar da regressão logística, e manter a Random Forest como modelo de aplicação.** Justificativa:

- os dois algoritmos de árvores tiveram ROC-AUC maior que a regressão logística nos cinco folds (0,763324 e 0,764669 contra 0,743488), com vantagem consistente entre as divisões;
- entre a Random Forest e o XGBoost há um empate: a diferença média é de 0,001345 e o vencedor muda de fold para fold (3 a 2 para o XGBoost);
- em caso de empate dentro do desvio entre folds, o critério combinado do projeto (relatório 08) é preferir o modelo mais simples. Consideramos a Random Forest mais simples, porque tem menos hiperparâmetros sensíveis e não depende de taxa de aprendizado nem de número de rodadas;
- a Random Forest já é o modelo avaliado e documentado neste relatório, e trocá-la por um empate técnico não traz ganho que justifique a mudança.

O XGBoost segue como alternativa próxima: tem a maior média (0,764669) e o menor desvio (0,0262), e trata os nulos sozinho. A validação favorece manter a Random Forest pelo critério de simplicidade diante de uma diferença média pequena.

O custo de usar árvores em vez da regressão é a interpretabilidade: a regressão logística explica o efeito de cada variável de forma direta, e os modelos de árvores, não. Se a Praso exigir justificar cada decisão de crédito, vale reavaliar a regressão logística, já que a perda é de cerca de 0,02 de ROC-AUC. Nenhum dos três modelos teve hiperparâmetros ajustados, então a comparação não mostra o limite de cada algoritmo.

- [x] Obter a ROC-AUC da regressão logística nos mesmos folds (relatório 08, SCRUM-29) e comparar com a Random Forest.
- [x] Avaliar o XGBoost nos mesmos folds (`credit_risk.application_xgboost`) e compará-lo com os outros dois modelos.
- [x] Analisar as diferenças por fold e registrar a escolha do modelo.
- [x] Integrar o baseline da SCRUM-29 ao notebook (`build_baseline_pipeline()`) e fazer o notebook salvar a figura.
- [x] Reexecutar os três modelos com o CSV oficial em 27/11 e atualizar os relatórios 07 e 08 e a figura.
- [x] Registrar a ROC-AUC por fold e o resumo dos dois controles da Random Forest, que já são
  executados pelo notebook. O controle de 500 árvores reproduz `modeling.py`. O de 200 preserva
  os parâmetros da floresta original e troca apenas o pré-processamento, isolando seu efeito.
- [x] Gerar a figura comparativa das curvas ROC e incluí-la no relatório.
- [x] Commitar o XGBoost (módulo, testes, notebook e figura de três curvas), registrar o hash desse commit (`50a03c5`) no cabeçalho e conferir que o notebook foi commitado sem saídas.

## Como reproduzir

```bash
# Na raiz do projeto, com o CSV original em data/raw/:
uv run --locked jupyter lab

# Abrir notebooks/06-application-random-forest.ipynb.
# Conferir o arquivo e seu SHA-256 e executar as células em ordem.
# O notebook compara a regressão logística, a Random Forest e o XGBoost nos mesmos folds
# e salva figures/07-application-random-forest/roc-comparison.png.

# Para obter as métricas da Random Forest no terminal:
uv run --locked python -m credit_risk.application_forest

# Para repetir a Random Forest com a configuração do pipeline comum:
uv run python -m credit_risk.application_forest --shared-pipeline

# Para obter as métricas do XGBoost no terminal:
uv run --locked python -m credit_risk.application_xgboost

# Para obter as métricas da regressão logística (SCRUM-29, branch scrum-29):
uv run python -m credit_risk.application_baseline

# Executar o notebook inteiro com o CSV original para gerar a figura.
```

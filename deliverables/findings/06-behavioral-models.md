# 06 — Modelo comportamental: baseline, árvores e o ganho do histórico de pedidos

|                       |                                                                                     |
| --------------------- | ----------------------------------------------------------------------------------- |
| **Autor(es)**         | Guilherme (revisão: Daniel)                                                         |
| **Data**              | 2026-11-18                                                                          |
| **Etapa**             | modelo comportamental (SCRUM-32 e SCRUM-33)                                         |
| **Status**            | rascunho (aguarda revisão)                                                          |
| **Notebook / commit** | `python -m credit_risk.behavioral_models` · branch `guilherme/behavioral-models`    |

> **Atualização (01/12/2026):** o [relatório 09](09-report-reproduction.md) refaz esta comparação com a validação repetida do relatório final e acrescenta modelos de aplicação treinados em todos os clientes. Contra a Random Forest de aplicação treinada assim, o ganho do histórico cai de cerca de 0,04 para 0,007 (p = 0,80). O 09 também mostra que parte do sinal vem do número de pedidos, que provavelmente reflete clientes que pararam de comprar depois do calote.

## Resultado em uma frase

Com o histórico de pedidos (sem o último pedido), a **regressão logística** chega a ROC-AUC de **0,707 ± 0,024**, contra 0,666 ± 0,030 só com as variáveis de aplicação na mesma população. As árvores não superam a logística, então **escolhemos a regressão logística** como modelo comportamental.

## Pergunta e hipótese

- **Perguntas:**
  1. O histórico de pedidos melhora a ordenação dos clientes em relação às variáveis de aplicação?
  2. Um algoritmo de árvores (random forest ou XGBoost) supera o baseline de regressão logística?
  3. Quanto a ROC-AUC muda quando o último pedido entra nos agregados (sensibilidade ao vazamento)?
- **Hipóteses:**
  1. Sim: o relatório 04 mostrou que o atraso dos pedidos anteriores separa moderadamente os inadimplentes.
  2. Pouco ou nada: a base é pequena e os sinais mais fortes do relatório 04 são quase monotônicos, o que favorece um modelo linear.
  3. Ela sobe. Se subir muito, o último pedido provavelmente carrega o calote.

## Setup

- **Dados:** `data/raw/clientes.csv` e `data/raw/pedidos.csv` (hashes em `docs/data-handling.md`), lidos por `credit_risk.behavioral.load_behavioral_data`.
- **População:** 662 clientes com 2 pedidos ou mais. É a mesma em todas as variantes.
- **Variáveis:**
  - **aplicação:** as 10 do modelo de aplicação (`credit_risk.application`);
  - **comportamental:** essas 10 mais os 8 agregados de pedidos (`credit_risk.orders.aggregate_orders`).
- **Último pedido:** fica **fora** dos agregados na versão principal. Ele entra **dentro** só na sensibilidade (decisão em `05-prediction-moment.md`).
- **Modelos** (`credit_risk.modeling`), todos com o pré-processamento dentro de um `Pipeline`:
  - **pré-processamento das categóricas:** as categorias com menos de 30 clientes no treino viram "outros", os nulos viram "ausente" e tudo é codificado em one-hot;
  - **regressão logística:** numéricas imputadas pela mediana, com indicador de ausência, e padronizadas;
  - **random forest:** 500 árvores, `min_samples_leaf=5`, numéricas imputadas pela mediana;
  - **XGBoost:** 300 árvores, `max_depth=3`, `learning_rate=0.05`, `subsample=0.8`, nulos tratados pelo próprio XGBoost;
  - **hiperparâmetros:** fixos, sem busca.
- **Validação:** validação cruzada estratificada com 5 folds, `random_state=42` (`behavioral_splits`). Os folds são os mesmos em todas as variantes.
- **Métrica:** ROC-AUC, média ± desvio entre folds.
- **Baseline:** regressão logística só com as variáveis de aplicação, na mesma população.

## Resultados

ROC-AUC média ± desvio entre os 5 folds.

| Variáveis | Último pedido | Regressão logística | Random forest | XGBoost |
|---|---|---|---|---|
| Aplicação | não usa | 0,666 ± 0,030 | 0,679 ± 0,040 | 0,672 ± 0,046 |
| **Comportamental** | **fora** | **0,707 ± 0,024** | 0,698 ± 0,033 | 0,694 ± 0,020 |
| Comportamental (sensibilidade) | dentro | 0,732 ± 0,027 | 0,747 ± 0,027 | 0,737 ± 0,012 |

ROC-AUC de cada fold. Os folds são os mesmos em todas as linhas, então dá para comparar linha a linha.

| Variáveis | Último pedido | Modelo | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|---|---|
| Aplicação | não usa | logística | 0,650 | 0,713 | 0,622 | 0,666 | 0,680 |
| Aplicação | não usa | random forest | 0,680 | 0,736 | 0,616 | 0,659 | 0,701 |
| Aplicação | não usa | XGBoost | 0,675 | 0,737 | 0,604 | 0,641 | 0,704 |
| Comportamental | fora | logística | 0,692 | 0,723 | 0,712 | 0,740 | 0,669 |
| Comportamental | fora | random forest | 0,726 | 0,644 | 0,676 | 0,732 | 0,712 |
| Comportamental | fora | XGBoost | 0,729 | 0,688 | 0,670 | 0,696 | 0,688 |
| Comportamental | dentro | logística | 0,746 | 0,743 | 0,731 | 0,761 | 0,681 |
| Comportamental | dentro | random forest | 0,768 | 0,718 | 0,748 | 0,783 | 0,716 |
| Comportamental | dentro | XGBoost | 0,733 | 0,734 | 0,739 | 0,758 | 0,720 |

## Análise

- **O histórico de pedidos ajuda.** Na regressão logística, ele soma **+0,041** de ROC-AUC e melhora 4 dos 5 folds. Nas árvores, o ganho é menor: +0,019 na random forest e +0,022 no XGBoost. Isso confirma a hipótese 1 e o relatório 04.
- **As árvores não vencem a logística.** Na versão principal, as diferenças entre os três algoritmos (até 0,013) são menores que o desvio entre folds (0,02 a 0,03), então eles empatam na prática. Com o empate, ficamos com o mais simples: a regressão logística. Ela é mais estável (menor desvio que a random forest) e mais fácil de explicar na política de crédito. Isso confirma a hipótese 2.
- **Colocar o último pedido nos agregados aumenta a ROC-AUC em todos os modelos e em todos os folds:**
  - **logística:** +0,025;
  - **random forest:** +0,049;
  - **XGBoost:** +0,043.
  
  O aumento é moderado, não um salto para perto de 1. Ele pode ser vazamento parcial, quando o último pedido é o calote ou já mostra o atraso que leva a ele. Pode também ser só um pedido a mais de histórico. Não dá para separar as duas coisas com estes dados, o que é coerente com o resultado inconclusivo do relatório 05. As árvores ganham mais com o último pedido, o que é compatível com elas capturarem um sinal muito específico dele.
- **Como reportar:** o número que defendemos é o da versão sem o último pedido (0,707). O valor com o último pedido (0,732) é um teto otimista, e não a estimativa do modelo.

## Limitações e riscos

- **Base pequena:** 662 clientes dão cerca de 130 por fold de validação. Diferenças menores que ~0,03 entre modelos não são confiáveis.
- **Hiperparâmetros fixos:** uma busca (por exemplo, validação cruzada aninhada) poderia melhorar as árvores, mas não houve tempo, e ela aumentaria o risco de overfitting na seleção.
- **Momento da previsão:** sem a data da previsão, não filtramos os clientes "ativos nos últimos 30 dias". Também seguimos sem saber se o último pedido é o calote, e a decisão de excluí-lo continua valendo até o professor responder.
- **Comparação com o modelo de aplicação:** a linha "Aplicação" usa só os clientes com 2 pedidos ou mais. O modelo de aplicação oficial (SCRUM-29/30) usa todos os clientes, então os números dele não são diretamente comparáveis com esta tabela.

## Decisão e próximos passos

- [x] **Modelo comportamental escolhido:** regressão logística com as 18 variáveis, sem o último pedido (ROC-AUC 0,707 ± 0,024).
- [ ] Usar esta tabela na política de crédito, parte comportamental (SCRUM-35), e no relatório final (SCRUM-37).
- [ ] Atualizar este relatório e o parâmetro `exclude_last_order` se o professor responder à pergunta sobre o momento da previsão.

## Como reproduzir

```bash
uv run python -m credit_risk.behavioral         # opcional: grava as bases em data/processed/
uv run python -m credit_risk.behavioral_models  # imprime a tabela e grava tables/06-behavioral-models.csv (local: *.csv fica fora do Git)
```

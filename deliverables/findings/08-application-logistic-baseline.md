# 08 — Modelo de aplicação: baseline de regressão logística

| | |
|---|---|
| **Autor(es)** | Lucas (revisão: Matheus) |
| **Data** | 2026-11-25 |
| **Data da execução final com a base oficial** | 2026-11-27 |
| **SHA-256 da execução final** | `252423906c7ef1f8b5de13ed9677f176fd28b190a4382988f99397d722709587` |
| **Etapa** | modelo de aplicação (SCRUM-29) |
| **Status** | concluído |
| **Notebook / commit** | `python -m credit_risk.application_baseline` · baseline no commit `713dde3` (branch `scrum-29`); comparação com a Random Forest e o XGBoost no commit `50a03c5` (relatório 07) |

## Resultado em uma frase

A regressão logística, usando só variáveis disponíveis antes do cadastro, chega a ROC-AUC de **0,743 ± 0,029** em 5 folds estratificados. Esse é o número que os outros algoritmos do modelo de aplicação (Random Forest, XGBoost) precisam superar.

## Pergunta e hipótese

- **Pergunta:** com as 10 variáveis de aplicação, um modelo linear simples já ordena os clientes novos melhor que o acaso (ROC-AUC 0,5)? Quanto?
- **Hipótese:** sim. Negativações, idade do CNPJ e presença nas plataformas são sinais de risco esperados, e tendências simples favorecem um modelo linear. Esperamos um ganho moderado, não um valor próximo de 1, porque os dados anteriores ao cadastro são limitados.
- **O que a exploração anterior sustenta:**
  - **Negativações: sustenta bem** (relatório 01). A taxa é de 27,9% sem negativação e 44,2% com, e cresce em faixas de contagem (27,9%, 39,6%, 42,7% e 52,1%). Ter algum sócio negativado separa ainda mais (22,1% contra 41,5%).
  - **Idade do CNPJ: sustenta** (relatório 03). A taxa cai em geral conforme o CNPJ fica mais antigo, de 56,6% nos recém-abertos a 6,2% acima de 8.000 dias, com pequenas oscilações no meio.
  - **Presença nas plataformas: sustenta só em parte** (relatório 02). A direção é a esperada (26,7% e 26,0% contra 32,0% e 31,7%, cerca de 5 a 6 p.p. a menos), mas a diferença é de significância limítrofe e não controla o segmento. No Google Maps ela se concentra nos clientes com 200 ou mais avaliações (14,1%), e as avaliações do iFood não mostram padrão claro.
  - **"Tendências simples favorecem um modelo linear": só em parte.** Negativações e idade do CNPJ têm tendência quase monotônica, mas há efeitos concentrados em faixas (Google Maps 200+) e relações irregulares, como o capital social (relatório 03), que não entra nesta versão. Isso é compatível com o resultado do relatório 07, em que a Random Forest superou a regressão logística nos cinco folds.

## Setup

- **Dados:** `data/raw/clientes.csv` (SHA-256 em `docs/data-handling.md`), lido por `credit_risk.application.load_application_data`. Foram avaliados **3.000 clientes**, com **940 inadimplentes (31,33%)**; os mesmos números do relatório 07, que usa o mesmo carregador.
- **Variáveis (10, todas conhecidas antes do cadastro; nada da tabela de pedidos):**
  - **cadastro:** `idade_cnpj` (faixa convertida no ponto médio; faixa aberta usa o limite conhecido), `segmento_cliente`, `fonte_cliente`, `natureza_juridica`;
  - **Serasa:** `serasa_tem_negativacao`, `serasa_contagem_negativacoes`, `serasa_socio_tem_negativacao`;
  - **plataformas:** `esta_no_ifood`, `esta_no_google_maps` e a faixa de avaliações do Google Maps (`google_maps_avaliacoes_faixa`).
  - As variáveis estão em `credit_risk.application.APPLICATION_FEATURES`; um teste confere que nenhuma coluna de pedidos entra.
- **Modelo (`credit_risk.modeling.build_pipeline("regressao_logistica", ...)`):** tudo dentro de um `Pipeline`, reajustado do zero no treino de cada fold:
  - **numéricas:** imputação pela mediana, com indicador de ausência, e padronização. A escala importa porque a regularização da logística penaliza coeficientes de variáveis em escalas diferentes de modo desigual;
  - **categóricas:** categorias com menos de 30 clientes no treino viram "outros" (evita aprender ruído de categorias raras), nulos viram "ausente" e o resultado é codificado em one-hot (categorias novas na validação são ignoradas);
  - **classificador:** `LogisticRegression(max_iter=2000)`, com a regularização L2 padrão do scikit-learn (`C=1`). Hiperparâmetros fixos, sem busca.
- **Validação:** validação cruzada estratificada com 5 folds, embaralhada, `random_state=42` (`credit_risk.application.application_splits`). Estratificar mantém a proporção de inadimplentes em cada fold, o que importa porque as classes são desbalanceadas. Os folds são os mesmos de todos os modelos de aplicação, então as comparações são linha a linha.
- **Métrica:** ROC-AUC calculada com a probabilidade de inadimplência na validação de cada fold; reportamos a média e o desvio entre folds (desvio populacional, `ddof=0`, como em `summarize_auc`). Escolhemos a ROC-AUC porque o que importa é ordenar bem os clientes, não acertar um limiar de decisão.
- **Referência de comparação:** o acaso (ROC-AUC 0,5). Este é o próprio baseline.

## Resultados

A execução de 27/11 com o CSV oficial é a referência desta comparação. A regressão logística obteve ROC-AUC de **0,743488 ± 0,028615**. A Random Forest e o XGBoost ficaram à frente nos cinco folds. O [relatório 07](07-application-random-forest.md) registra a divergência de hash da rodada de 26/11 e detalha a escolha do modelo de aplicação.

| Variante | ROC-AUC (média ± desvio) | Observação |
|---|---|---|
| Acaso | 0,500 | referência |
| **Regressão logística (baseline)** | **0,743 ± 0,029** | 10 variáveis de aplicação, 5 folds |
| Random Forest (relatório 07) | 0,763 ± 0,030 | Mesmos folds e variáveis; vence a regressão nos 5 folds |
| XGBoost (relatório 07) | 0,765 ± 0,026 | Mesmos folds e variáveis; vence a regressão nos 5 folds; empata com a Random Forest |

ROC-AUC de cada fold (mesmos folds dos outros modelos de aplicação):

| | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
| Regressão logística | 0,740 | 0,757 | 0,774 | 0,691 | 0,756 |
| Random Forest | 0,760 | 0,775 | 0,795 | 0,708 | 0,779 |
| XGBoost | 0,751 | 0,782 | 0,787 | 0,719 | 0,784 |
| Diferença (floresta − regressão) | +0,020 | +0,018 | +0,021 | +0,018 | +0,023 |
| Diferença (XGBoost − regressão) | +0,011 | +0,025 | +0,013 | +0,029 | +0,028 |

## Análise

- **A hipótese se confirmou.** Com só 10 variáveis disponíveis antes do cadastro, a ROC-AUC média de 0,743 fica bem acima do acaso (0,5) e longe de 1. Em termos práticos, o modelo ordena os clientes de forma útil, mas ainda erra bastante: dá para separar a maior parte dos pares "inadimplente × adimplente", não todos. É um ganho moderado, como esperado para dados anteriores ao cadastro.
- **O resultado é estável entre folds.** Os cinco valores ficam entre 0,691 e 0,774, e o desvio de 0,029 é cerca de 4% da média. Nenhum fold chega perto do acaso, então o resultado não depende de uma divisão de sorte.
- **O fold 4 é o mais baixo (0,691).** Ele fica cerca de 0,05 abaixo da média, e o fold 3 é o mais alto (0,774). Com ~1/5 da base em cada validação, essa variação é compatível com o acaso da divisão. A comparação com a Random Forest mostra que o fold 4 é "mais difícil" para os dois modelos: ela também tem o menor valor nele (0,708) e o maior no fold 3 (0,795).
- **Consequência para a comparação de modelos:** como o desvio é 0,029, diferenças de média menores que isso entre a logística e outro algoritmo não bastam, sozinhas, para dizer que um é melhor. O que ajuda é olhar fold a fold: se um modelo ganha em todos os folds, a vantagem é mais confiável do que se ganhar em apenas alguns.
- **Comparação com a Random Forest (relatório 07):** a Random Forest teve ROC-AUC média de 0,763 contra 0,743 da regressão logística, cerca de 0,020 a mais, e ficou à frente nos cinco folds (diferenças de +0,018 a +0,023). A diferença entre as médias é menor que o desvio entre folds (≈ 0,03), mas isso não basta para tratá-la como empate: os dois modelos oscilam juntos de um fold para o outro (ambos pior no 4 e melhor no 3), e a diferença entre eles varia pouco. É o critério fold a fold descrito acima, e a vantagem se repete em todas as divisões. Os folds compartilham dados de treino e foram usados também para a escolha, então isso não é um teste estatístico formal. O ganho é moderado e o custo é a interpretabilidade, que é melhor na regressão logística. O XGBoost também ficou à frente da regressão logística nos cinco folds (média 0,764669, diferenças de +0,010858 a +0,028687), e empatou com a Random Forest (diferença média de 0,001, com o vencedor mudando de fold para fold). Pelo critério de preferir o mais simples em caso de empate, o relatório 07 mantém a Random Forest para o modelo de aplicação, com o XGBoost como alternativa equivalente.

## Limitações e riscos

- **Vazamento:** só entram variáveis conhecidas antes do cadastro, e imputação, agrupamento de raras, codificação e escala são ajustados só no treino (dentro do `Pipeline`). Um teste confere que a mediana imputada vem do treino.
- **Validação interna:** a ROC-AUC mede o desempenho dentro desta base. As variáveis foram escolhidas a partir da exploração da mesma base, então o número não é uma medida em amostra independente.
- **O que a ROC-AUC não diz:** ela avalia a ordenação do risco, não a calibração das probabilidades nem um limiar de aprovação. O desvio entre folds descreve dispersão; não é intervalo de confiança nem prova, sozinho, diferença entre modelos.
- **Variáveis fora do modelo:** `uf`, `municipio`, `cnae_codigo`, `capital_social` e `serasa_credores` não entram nesta versão (fora do contrato compartilhado das 10 variáveis). Podem melhorar o modelo em um experimento futuro.
- **Hiperparâmetros fixos:** sem busca, para evitar overfitting na seleção com uma base pequena.

## Decisão e próximos passos

- [x] Rodar o comando abaixo e registrar a ROC-AUC (feito em 2026-11-25).
- [x] Confirmar a comparação em 27/11 com o CSV oficial e registrar a data e o SHA-256.
- [x] Preencher o nº de clientes e a taxa de inadimplentes na seção Setup.
- [x] Atualizar o relatório 07 (Random Forest) com este baseline e as diferenças por fold.
- [x] Escolher o modelo de aplicação final comparando regressão logística, Random Forest e XGBoost nos mesmos folds; em caso de empate dentro do desvio entre folds, preferir o mais simples. Feito no relatório 07: as árvores superam a regressão, Random Forest e XGBoost empatam, e a escolha é a Random Forest.

## Como reproduzir

```bash
uv run python -m credit_risk.application_baseline
# imprime a ROC-AUC de cada fold e grava deliverables/findings/tables/08-application-logistic-baseline.csv
# (local: *.csv fica fora do Git)
```

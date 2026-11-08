# 01 — Exploração Serasa e inadimplência

| | |
|---|---|
| **Autor** | Matheus |
| **Data de preparação** | 2026-11-07 |
| **Etapa / tarefa** | Exploração - Serasa |
| **Status** | concluído |
| **Notebook / commit de implementação** | [01-serasa-exploration.ipynb](../../notebooks/01-serasa-exploration.ipynb) · `86b3e7a` |

## Resultado em uma frase

Na população analisada, a negativação do cliente e de algum sócio estiveram associadas a maior inadimplência, com diferenças de 16,31 e 19,36 p.p. em relação aos respectivos grupos sem a restrição, justificando testes na modelagem sem demonstrar causalidade ou ganho preditivo.

## Pergunta e hipótese

- **Pergunta:** negativações, protestos, negativação de sócios e características dos credores
  estão associados a diferenças na taxa de inadimplência dos clientes?
- **Hipótese anterior à análise:** clientes com restrições apresentam maior inadimplência
  que a referência geral e que clientes sem a respectiva restrição; contagens e segmentos
  de credores podem diferenciar grupos de risco.

## Setup

- **Dados e execução:** `data/raw/clientes.csv`; SHA-256: `252423906c7ef1f8b5de13ed9677f176fd28b190a4382988f99397d722709587`; data da execução real:
  2026-11-07, com `USE_SYNTHETIC_DATA = False`. Leitura configurada com vírgula, `utf-8-sig` e colunas como texto.
- **População e filtros implementados:** todas as linhas do arquivo carregado, sem filtros
  de clientes, amostragem, descarte de linhas ou remoção automática de duplicatas. A leitura
  seleciona apenas `id_cliente`, `inadimplente` e as quatro colunas Serasa; essa seleção de
  colunas não reduz a população. Identificadores ausentes, não escalares ou duplicados
  interrompem a análise, em vez de serem corrigidos por exclusão de clientes. O notebook
  não utiliza pedidos nem aplica recorte temporal.
- **Alvo:** total de clientes 3.000; alvos válidos 3.000; ausentes 0;
  inválidos 0; inadimplentes entre os válidos 940; taxa geral 31,33 %.
- **Variáveis e tratamento:** funções em [serasa.py](../../src/credit_risk/serasa.py), com
  resumos em [serasa_analysis.py](../../src/credit_risk/serasa_analysis.py). Contagens exatas
  usam faixas fixas `0`, `1`, `2–4`, `5+`; ausentes e inválidos são grupos separados, sem
  imputação ou arredondamento. Sócio usa `0`/`1` e booleanos equivalentes. Credores geram
  quantidade observada, diversidade e presença por segmento, contando repetições como
  empresas distintas e presença como indicador binário. O vocabulário é obtido das listas
  válidas da população carregada para esta exploração, sem selecionar segmentos pelo alvo.
- **Referência:** taxa geral da mesma população com alvo válido. As taxas dividem os
  inadimplentes pelos alvos válidos do grupo; sem denominador, a taxa é indefinida.
  Alvos ausentes ou inválidos permanecem no total de clientes e no diagnóstico de qualidade,
  mas não entram no denominador das taxas. Uma informação Serasa inválida não exclui um
  alvo válido da referência geral; o cliente aparece no grupo `Inválido` daquela variável.
  A diferença em pontos percentuais é `100 × (taxa do grupo − taxa geral)`.
- **Suporte pequeno:** grupos com menos de **30 alvos válidos**, conforme `MIN_GROUP_SIZE = 30`
  no notebook, recebem `small_group = True`. O limite apenas sinaliza suporte pequeno;
  não exclui grupos, não altera o denominador e não demonstra significância estatística.
- **Segmentos de credores exibidos neste relatório:** apenas os que têm ao menos 30 alvos
  válidos entre os clientes com o segmento (o mesmo `MIN_GROUP_SIZE`, escolhido sem consultar
  as taxas); são sete. Os demais ficam agrupados em "Outros" e suas taxas individuais **não são
  publicadas**: um grupo com poucos clientes revela quase o desfecho individual de cada um,
  o que vai contra o termo de confidencialidade. O notebook local continua calculando todos.
- **Modelo e métrica:** não há treinamento nesta exploração; ROC-AUC e validação cruzada
  pertencem à etapa de modelagem. O notebook não cria divisão treino/teste nem reserva
  amostra para avaliação independente: os resumos descrevem o arquivo carregado. Se houver
  um conjunto de teste reservado externamente, ele deve permanecer fora dessa população;
  o código não reconhece essa reserva automaticamente. Na modelagem futura, a divisão deve
  anteceder os tratamentos aprendidos dos dados.

## Resultados

| Análise / grupos comparados | n válido por grupo | Taxas (%) | Diferença para a referência (p.p.) |
|---|---|---|---|
| Negativação: com / sem | Com: 631<br>Sem: 2.369<br>Ausente*: 0<br>Inválido*: 0 | Com: 44,22<br>Sem: 27,90<br>Ausente*: Indefinida<br>Inválido*: Indefinida | Com: +12,88<br>Sem: -3,43<br>Ausente*: Indefinida<br>Inválido*: Indefinida |
| Negativações: faixas de contagem | 0: 2.369<br>1: 212<br>2–4: 248<br>5+: 171<br>Ausente*: 0<br>Inválido*: 0 | 0: 27,90<br>1: 39,62<br>2–4: 42,74<br>5+: 52,05<br>Ausente*: Indefinida<br>Inválido*: Indefinida | 0: -3,43<br>1: +8,29<br>2–4: +11,41<br>5+: +20,71<br>Ausente*: Indefinida<br>Inválido*: Indefinida |
| Protesto: com / sem | Com: 231<br>Sem: 2.769<br>Ausente*: 0<br>Inválido*: 0 | Com: 37,66<br>Sem: 30,81<br>Ausente*: Indefinida<br>Inválido*: Indefinida | Com: +6,33<br>Sem: -0,53<br>Ausente*: Indefinida<br>Inválido*: Indefinida |
| Protestos: faixas de contagem | 0: 2.769<br>1: 104<br>2–4: 84<br>5+: 43<br>Ausente*: 0<br>Inválido*: 0 | 0: 30,81<br>1: 33,65<br>2–4: 39,29<br>5+: 44,19<br>Ausente*: Indefinida<br>Inválido*: Indefinida | 0: -0,53<br>1: +2,32<br>2–4: +7,95<br>5+: +12,85<br>Ausente*: Indefinida<br>Inválido*: Indefinida |
| Sócio negativado: sim / não | Sim: 1.427<br>Não: 1.573<br>Ausente*: 0<br>Inválido*: 0 | Sim: 41,49<br>Não: 22,12<br>Ausente*: Indefinida<br>Inválido*: Indefinida | Sim: +10,15<br>Não: -9,21<br>Ausente*: Indefinida<br>Inválido*: Indefinida |
| Credores observados: quantidades | 0: 2.466<br>1: 324<br>2: 99<br>3: 70<br>4*: 29<br>5*: 7<br>Inválido*: 5 | 0: 27,62<br>1: 37,65<br>2: 58,59<br>3: 64,29<br>4*: 89,66<br>5*: 85,71<br>Inválido*: 40,00 | 0: -3,72<br>1: +6,32<br>2: +27,25<br>3: +32,95<br>4*: +58,32<br>5*: +54,38<br>Inválido*: +8,67 |
| Segmentos distintos: quantidades | 0: 2.466<br>1: 354<br>2: 104<br>3: 58<br>4*: 12<br>5*: 1<br>Inválido*: 5 | 0: 27,62<br>1: 39,27<br>2: 62,50<br>3: 72,41<br>4*: 83,33<br>5*: 100,00<br>Inválido*: 40,00 | 0: -3,72<br>1: +7,93<br>2: +31,17<br>3: +41,08<br>4*: +52,00<br>5*: +68,67<br>Inválido*: +8,67 |
| Segmentos com n ≥ 30 na presença: presença / ausência | Alimentos e Bebidas: 161 / 2.834<br>Bancos e Financeiro: 160 / 2.835<br>Distribuição: 74 / 2.921<br>Financeiro: 78 / 2.917<br>Saúde: 56 / 2.939<br>Tecnologia e Pagamentos: 87 / 2.908<br>Telecomunicações: 41 / 2.954<br>Inválido* (em cada segmento): 5 | Alimentos e Bebidas: 65,84 / 29,36<br>Bancos e Financeiro: 58,75 / 29,77<br>Distribuição: 64,86 / 30,47<br>Financeiro: 64,10 / 30,44<br>Saúde: 42,86 / 31,10<br>Tecnologia e Pagamentos: 43,68 / 30,95<br>Telecomunicações: 39,02 / 31,21<br>Inválido*: 40,00 | Alimentos e Bebidas: +34,51 / -1,98<br>Bancos e Financeiro: +27,42 / -1,56<br>Distribuição: +33,53 / -0,86<br>Financeiro: +32,77 / -0,89<br>Saúde: +11,52 / -0,23<br>Tecnologia e Pagamentos: +12,34 / -0,38<br>Telecomunicações: +7,69 / -0,12<br>Inválido*: +8,67 |

**Qualidade dos dados:** O diagnóstico `quality` apresenta 3.000 registros válidos e nenhum ausente ou inválido para o alvo, as duas contagens e o indicador de sócio. Em credores, há 529 listas válidas (17,63%), 2.466 nulos (82,20%) e cinco listas inválidas (0,17%). Conforme o dicionário, os nulos de credores foram tratados como zero dívida observada; isso não comprova ausência de qualquer dívida nem indica, por si só, falha de preenchimento. As cinco listas inválidas foram mantidas separadas do zero e da ausência de cada segmento: têm cinco alvos válidos, dois inadimplentes e taxa de 40,00%, com suporte pequeno. Em cada segmento, presença e ausência somam 2.995 clientes e 938 inadimplentes; incluindo o grupo inválido, recuperam-se 3.000 e 940. Nas restrições, as categorias Ausente e Inválido têm n=0 e taxa indefinida. O asterisco no quadro reproduz `small_group` das capturas e não demonstra significância.

## Análise

As comparações usam 3.000 alvos válidos, sem perdas por alvo ausente ou inválido. O cálculo geral é consistente com 940 ÷ 3.000 = 31,33%. As diferenças para essa referência, mostradas na tabela, são distintas das diferenças diretas entre presença e ausência, discutidas abaixo.

A hipótese descritiva é compatível com as três comparações binárias de restrições. Com negativação, há 279 inadimplentes entre 631 clientes (44,22%), contra 661 entre 2.369 sem negativação (27,90%): diferença de 16,31 p.p. entre os grupos e +12,88 p.p. do grupo com negativação para a referência geral. Nas faixas 0, 1, 2–4 e 5+, as taxas aumentam de forma monotônica: 27,90%, 39,62%, 42,74% e 52,05%, com suportes de 2.369, 212, 248 e 171, respectivamente.

Com protesto, são 87 inadimplentes entre 231 clientes (37,66%), contra 853 entre 2.769 sem protesto (30,81%): diferença de 6,86 p.p. entre os grupos e +6,33 p.p. para a referência no grupo com protesto. As faixas também apresentam crescimento monotônico, de 30,81% para 33,65%, 39,29% e 44,19%. Contudo, os suportes nas faixas positivas são menores: 104, 84 e 43. A faixa 5+ não foi sinalizada como pequena, mas seus 19 inadimplentes entre 43 clientes exigem cautela. A diferença de +2,32 p.p. para a referência na faixa de um protesto não constitui, isoladamente, evidência definitiva.

Com algum sócio negativado, há 592 inadimplentes entre 1.427 clientes (41,49%), contra 348 entre 1.573 sem sócio negativado (22,12%). A diferença de 19,36 p.p. é a maior entre essas três comparações binárias, com ambos os grupos numerosos. O grupo com sócio negativado fica +10,15 p.p. acima da referência. Essa separação não demonstra que a variável terá a maior contribuição preditiva quando combinada com as demais.

Entre os 529 clientes com pelo menos um credor observado, há 257 inadimplentes (48,58%), contra 681 entre 2.466 sem credor observado (27,62%): diferença de 20,97 p.p. entre esses grupos, excluindo apenas dessa comparação as cinco listas inválidas. A referência geral do relatório continua sendo 940/3.000. Nas categorias de zero a três credores, as taxas crescem de 27,62% para 37,65%, 58,59% e 64,29%, com suportes de 2.466, 324, 99 e 70. Quatro e cinco credores têm taxas de 89,66% e 85,71%, mas apenas 29 e sete clientes. A queda entre quatro e cinco contraria o crescimento estritamente monotônico em toda a escala, sem sustentar uma conclusão de redução de risco.

A diversidade observada apresenta taxas de 27,62%, 39,27%, 62,50% e 72,41% para zero, um, dois e três segmentos, com suportes de 2.466, 354, 104 e 58. As taxas de 83,33% e 100,00% com quatro e cinco segmentos apoiam-se em apenas 12 e um cliente. Portanto, os extremos são inconclusivos para estimativas estáveis. Quantidade e diversidade podem carregar informações sobrepostas e não revelam necessariamente os totais reais de credores ou segmentos.

Nos sete segmentos selecionados, a presença tem taxa superior à ausência e à referência geral. As taxas com presença são 65,84% em Alimentos e Bebidas (n=161), 64,86% em Distribuição (n=74), 64,10% em Financeiro (n=78), 58,75% em Bancos e Financeiro (n=160), 43,68% em Tecnologia e Pagamentos (n=87), 42,86% em Saúde (n=56) e 39,02% em Telecomunicações (n=41). A interpretação se refere ao segmento do credor registrado, não necessariamente ao setor de atividade do cliente. A ausência de um segmento inclui clientes sem credor observado; parte do contraste pode refletir a presença e a quantidade de dívidas observadas, sem demonstrar efeito independente do segmento. Os segmentos se sobrepõem e seus suportes não devem ser somados.

Os outros 23 segmentos foram sinalizados como pequenos na presença, com suportes entre um e 25, e são tratados em conjunto como "Outros". Suas taxas individuais não são publicadas, porque com tão poucos clientes cada taxa equivale ao desfecho de poucos indivíduos (confidencialidade). Na execução local, esses grupos tiveram taxas muito dispersas, algumas acima e outras abaixo da referência geral, inclusive contrárias à hipótese. Isso é esperado com suporte tão pequeno e não sustenta classificações estáveis de maior ou menor risco, nem efeito protetor. Não houve inversão da hipótese nas três comparações binárias de restrições, mas não foram apresentados intervalos de confiança, testes inferenciais, controles conjuntos ou avaliação fora da amostra. A ausência isolada de uma restrição também não caracteriza, por si só, baixa probabilidade de inadimplência.

## Limitações e riscos

- A análise é descritiva: associação não demonstra causalidade, desempenho preditivo fora
  da amostra ou justificativa para uma decisão automática de crédito.
- A lista mostra até cinco credores recentes. A quantidade e a diversidade observadas
  não revelam necessariamente os totais reais. Um cliente pode pertencer a vários segmentos;
  seus totais não devem ser somados como grupos exclusivos.
- Credores nulos representam zero dívida observada conforme o dicionário; nulos nas
  contagens e no sócio permanecem desconhecidos. Listas inválidas não são interpretadas
  como zero. Intervalos nas contagens ainda são marcados inválidos, sem aproximação.
- Na modelagem, vocabulário de segmentos e demais tratamentos aprendidos devem ser
  ajustados somente no treino de cada divisão/fold.
- **Limitações observadas nesta execução:** os grupos com quatro ou cinco credores, quatro ou cinco segmentos e 23 presenças de segmentos têm menos de 30 alvos válidos, exigindo cautela na interpretação das taxas. Foram identificadas cinco listas de credores inválidas, mantidas em grupo separado.

## Decisão e próximos passos

- **Encaminhamento já definido:** disponibilizar contagens, indicadores de restrições e
  características dos credores como variáveis candidatas à modelagem, sem presumir ganho
  preditivo. Comparar seu desempenho na etapa de modelos, com ROC-AUC e validação adequada;
  ajustar o vocabulário de segmentos apenas no treino de cada divisão/fold.
- **Decisão baseada nos achados:** priorizar na modelagem o indicador de sócio negativado e a presença e contagem de negativações, considerando as diferenças observadas e o suporte dos grupos. Avaliar também protestos, quantidade de credores, diversidade e segmentos. Revisar as cinco listas inválidas e avaliar o tratamento das categorias com poucos clientes. Comparar a contribuição das variáveis na validação prevista. Não presumir ganho de ROC-AUC.

## Como reproduzir

Na raiz do repositório, com os originais locais e seguindo o
[guia de confidencialidade](../../docs/data-handling.md):

```powershell
uv sync
uv run jupyter lab
```

Abra o notebook indicado, confira o arquivo/hash, separador, codificação, população e suporte
mínimo. Para a execução real local, use `USE_SYNTHETIC_DATA = False`, reinicie o kernel e
execute todas as células em ordem. Não é necessário gerar uma base em `data/processed/`.
O modo fictício verifica a execução, mas não produz os achados deste relatório.

Depois, restaure `USE_SYNTHETIC_DATA = True`, salve e feche a aba do notebook:

```powershell
uv run nbstripout notebooks/01-serasa-exploration.ipynb
uv run nbstripout --verify notebooks/01-serasa-exploration.ipynb
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

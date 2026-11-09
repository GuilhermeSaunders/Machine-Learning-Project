# 02 — Exploração iFood e Google Maps e inadimplência

| | |
|---|---|
| **Autor(es)** | Lucas |
| **Data** | 2026-11-08 |
| **Etapa** | exploração |
| **Status** | concluído |
| **Notebook / commit** | [02-platforms-exploration.ipynb](../../notebooks/02-platforms-exploration.ipynb) · `70d9fd9` |

## Resultado em uma frase

Estar no iFood ou no Google Maps esteve associado a menos inadimplência (26,7% contra 32,0% e 26,0% contra 31,7%, ou seja, 5,3 e 5,8 p.p. a menos), na direção da hipótese, mas com diferença moderada e sem controle por segmento; no Google Maps a diferença se concentra nos clientes com 200 ou mais avaliações (14,1%), enquanto a nota e as avaliações do iFood não mostraram padrão claro. Vale testar a presença e a contagem de avaliações do Google Maps no baseline, sem demonstrar causalidade nem ganho preditivo.

## Pergunta e hipótese

- **Pergunta:** estar (ou não) no iFood e no Google Maps, e as faixas de preço, de nota e de contagem de avaliações, estão associados a diferenças na taxa de inadimplência?
- **Hipótese anterior à análise:** estar nas plataformas indica um negócio ativo e visível, então esperamos **menor** inadimplência entre quem está presente. Dentro do Google Maps, esperamos relação monotônica com a nota (nota maior, menos inadimplência) e com a contagem de avaliações. Para o iFood, não temos expectativa forte sobre a faixa de preço.

## Setup

- **Dados:** `data/raw/clientes.csv`; SHA-256 `8a324a7996331ae6c2b6bf228dc09d7deeca8c41203417a107a7e2e0bda0ee28`; execução real em 2026-11-08, com `USE_SYNTHETIC_DATA = False`. Leitura com as colunas como texto, apenas as 7 colunas necessárias.
- **População e filtros:** 3.000 clientes; alvos válidos 3.000, ausentes 0 e inválidos 0; 940 inadimplentes; taxa geral de 31,33%. Nenhum cliente foi descartado nem imputado.
- **Variáveis:** funções em [platforms.py](../../src/credit_risk/platforms.py) e resumos em [platforms_analysis.py](../../src/credit_risk/platforms_analysis.py).
  - **Presença:** `esta_no_ifood` e `esta_no_google_maps` valem 1 quando alguma coluna da plataforma é não nula. Nulo significa "não está na plataforma" (dicionário em `docs/specification/02-data.md`), por isso vira informação em vez de ser imputado.
  - **Faixas fixas, definidas sem olhar o alvo:** nota do Google Maps `<3,5`, `3,5–4,2`, `4,2–4,6`, `≥4,6`; contagens de avaliações `0`, `1–9`, `10–49`, `50–199`, `200+`; preço `$` a `$$$$`; site `Sim`/`Não`. Nulo vira "Ausente" e valor fora do formato vira "Inválido", ambos grupos separados.
  - **Intervalos:** nota e contagens de avaliações vêm como intervalos de texto, como `(0, 5]`. Cada intervalo foi convertido para o **ponto médio** antes de entrar na faixa, o que é uma aproximação. Essa conversão foi adicionada depois de ver o formato dos dados (e não o alvo).
  - **Cuidado:** `google_maps_tem_website = 0` (está no Maps, sem site) é diferente de nulo (fora do Maps).
- **Modelo, validação e ROC-AUC:** não se aplicam; esta rodada é exploratória e descritiva.
- **Referência de comparação:** taxa geral de inadimplência entre os clientes com alvo válido (31,33%). Grupos com menos de 30 alvos válidos são sinalizados como suporte pequeno, sem serem excluídos.

## Resultados

Presença (todos os grupos com suporte suficiente):

| Grupo | Clientes | Inadimplentes | Taxa de inadimplência | Diferença para a referência (p.p.) |
|---|---|---|---|---|
| Está no iFood | 363 | 97 | 26,72% | −4,61 |
| Não está no iFood | 2.637 | 843 | 31,97% | +0,63 |
| Está no Google Maps | 208 | 54 | 25,96% | −5,37 |
| Não está no Google Maps | 2.792 | 886 | 31,73% | +0,40 |

Faixa de preço no iFood (entre os 363 clientes presentes e os 3 inválidos):

| Faixa | Clientes | Taxa | Diferença (p.p.) | Observação |
|---|---|---|---|---|
| `$` | 284 | 26,41% | −4,92 | |
| `$$` | 29 | 17,24% | −14,09 | suporte pequeno |
| `$$$` | 34 | 32,35% | +1,02 | |
| `$$$$` | 13 | 46,15% | +14,82 | suporte pequeno |
| Inválido | 3 | 0,00% | −31,33 | suporte pequeno |

Contagem de avaliações no iFood (a faixa `0` ficou vazia e "Inválido" ficou com 0 clientes):

| Faixa | Clientes | Taxa | Diferença (p.p.) | Observação |
|---|---|---|---|---|
| `1–9` | 74 | 28,38% | −2,95 | |
| `10–49` | 67 | 28,36% | −2,98 | |
| `50–199` | 29 | 24,14% | −7,20 | suporte pequeno |
| `200+` | 16 | 37,50% | +6,17 | suporte pequeno |
| Ausente | 2.814 | 31,52% | +0,19 | inclui quem está fora do iFood |

Site no Google Maps: os 208 clientes presentes têm site (`Sim`, taxa 25,96%), e nenhum tem `Não` nem valor inválido; os demais estão em "Ausente" (2.792 clientes, 31,73%). Os grupos são idênticos aos da presença no Google Maps.

Contagem de avaliações no Google Maps (a faixa `0` ficou vazia, "Inválido" ficou com 0 clientes e os 208 clientes presentes têm contagem):

| Faixa | Clientes | Taxa | Diferença (p.p.) | Observação |
|---|---|---|---|---|
| `1–9` | 48 | 37,50% | +6,17 | |
| `10–49` | 46 | 28,26% | −3,07 | |
| `50–199` | 36 | 33,33% | +2,00 | |
| `200+` | 78 | 14,10% | −17,23 | |
| Ausente | 2.792 | 31,73% | +0,40 | quem está fora do Google Maps |

Nota no Google Maps: só 34 dos 208 clientes presentes têm nota válida (os outros 174 estão em "Ausente", com a nota nula). Todas as faixas têm menos de 30 clientes e a faixa `4,2–4,6` ficou vazia.

| Faixa | Clientes | Taxa | Diferença (p.p.) | Observação |
|---|---|---|---|---|
| `<3,5` | 6 | 0,00% | −31,33 | suporte pequeno |
| `3,5–4,2` | 8 | 37,50% | +6,17 | suporte pequeno |
| `4,2–4,6` | 0 | n/d | n/d | vazia |
| `≥4,6` | 20 | 35,00% | +3,67 | suporte pequeno |
| Ausente | 2.966 | 31,36% | +0,02 | fora do Maps (2.792) ou sem nota (174) |

![Taxa de inadimplência por faixa de avaliações no iFood: as faixas com suporte suficiente (1–9 e 10–49) têm 28,4% e as de suporte pequeno (laranja) não seguem ordem.](figures/02-ifood-google-maps-exploration/ifood-avaliacoes.png)

*Figura 1 — Avaliações no iFood. A linha tracejada é a referência geral (31,33%). Barras laranja têm menos de 30 alvos válidos. Não há relação monotônica.*

![Taxa de inadimplência por faixa de avaliações no Google Maps: a faixa 200+ tem 14,1%, bem abaixo da referência, e as outras faixas ficam entre 28% e 38%.](figures/02-ifood-google-maps-exploration/google-maps-avaliacoes.png)

*Figura 2 — Avaliações no Google Maps. A faixa `200+` (78 clientes) tem a menor taxa, 14,1%, bem abaixo da referência (31,33%).*

## Análise

- **Presença:** a hipótese de menor inadimplência entre os presentes se confirmou na direção, nas duas plataformas. A diferença entre quem está e quem não está é de cerca de 5,3 p.p. no iFood e 5,8 p.p. no Google Maps. Um cálculo aproximado do erro-padrão da diferença entre duas proporções dá z ≈ 2,1 para o iFood e z ≈ 1,8 para o Google Maps. Portanto, as diferenças são sugestivas, mas de significância limítrofe, já que os grupos presentes são pequenos (363 e 208 clientes). Não foi feito teste formal. A presença é pouco comum: 12% dos clientes estão no iFood e 7% no Google Maps.
- **Faixa de preço:** não há padrão claro. A faixa `$` (a única grande) está 4,9 p.p. abaixo da referência, e as faixas `$$` e `$$$$`, que mostram as maiores diferenças, têm menos de 30 clientes, então as taxas delas são instáveis.
- **Avaliações no iFood:** a hipótese de relação monotônica não se confirmou. As faixas `1–9` e `10–49` têm a mesma taxa (28,4%), e a faixa `200+` (16 clientes) tem a taxa mais alta, mas com suporte pequeno. O número de avaliações não mostra associação clara.
- **Site no Google Maps:** a variável é redundante com a presença no Google Maps, já que todo cliente presente tem site. Não acrescenta informação.
- **Avaliações no Google Maps:** é o resultado mais forte da exploração. Os clientes com 200 ou mais avaliações têm 14,1% de inadimplência (11 de 78), 17,2 p.p. abaixo da referência. Uma conta aproximada compara esse grupo com o resto dos presentes no Maps (33,1%, 43 de 130) e dá z ≈ 3,3. As outras três faixas ficam entre 28% e 38%, sem ordem clara. Excluindo a faixa `200+`, os presentes no Google Maps têm taxa parecida com a dos ausentes (33,1% contra 31,7%), então a diferença de presença no Maps se concentra nesse grupo. Como foram comparadas várias faixas, convém tratar o resultado como hipótese para a modelagem e não como confirmação.
- **Nota no Google Maps:** inconclusivo. Só 34 clientes têm nota, as três faixas ocupadas têm menos de 30 clientes (6, 8 e 20), e as taxas (0%, 37,5% e 35,0%) não seguem relação monotônica. A faixa `4,2–4,6` vazia sugere que os intervalos originais da nota não casam bem com os cortes fixos aplicados ao ponto médio.

## Limitações e riscos

- **Associação não é causalidade.** Estar nas plataformas pode refletir o segmento do cliente (por exemplo, restaurantes estarem no iFood por definição) e não o risco. A análise não controla `segmento_cliente`.
- **Suporte pequeno:** só 363 e 208 clientes estão nas plataformas, e várias faixas têm menos de 30 clientes, o que deixa as taxas instáveis. Não foi feita comparação formal entre grupos.
- **Rótulo "Ausente" ambíguo:** mistura quem está fora da plataforma com quem está nela mas tem o campo nulo. No iFood são cerca de 177 clientes na contagem; na nota do Google Maps são 174. Foram obtidos por diferença de totais, assumindo que quem está fora tem o campo nulo. Na contagem de avaliações do Google Maps não há esse problema, porque os 208 presentes têm contagem.
- **Comparações múltiplas:** foram examinadas muitas faixas, então uma diferença isolada (como a de `200+` no Google Maps) pode ocorrer por acaso e precisa de confirmação na modelagem.
- **Ponto médio dos intervalos:** aproxima o valor real e pode distorcer as faixas se os intervalos originais forem largos.
- **Cortes fixos e arbitrários:** as faixas foram escolhidas sem olhar o alvo, mas podem não ser as melhores para separar risco.
- **Redundância:** `google_maps_tem_website` repete a presença no Google Maps; as presenças nas duas plataformas podem se sobrepor, mas essa sobreposição não foi medida.
- **Vazamento:** as variáveis de presença e as faixas fixas não usam o alvo nem o conjunto inteiro, e usam só dados disponíveis antes do cadastro. Isso precisa ser confirmado quando forem para o `Pipeline` do modelo de aplicação.
- Resumos descritivos não medem desempenho preditivo fora da amostra.

## Decisão e próximos passos

- [ ] Testar `esta_no_ifood`, `esta_no_google_maps` e a faixa de avaliações do Google Maps (principalmente `200+`) no baseline (regressão logística) do modelo de aplicação; descartar `google_maps_tem_website` por ser redundante.
- [ ] Cruzar a presença com `segmento_cliente` para separar o efeito do segmento.
- [ ] Medir a sobreposição entre iFood e Google Maps.
- [ ] Ajustar as faixas da nota do Google Maps aos intervalos originais (listar os rótulos distintos) e decidir se separa "Ausente" em "Fora da plataforma" e "Sem valor".

## Como reproduzir

```bash
uv sync
uv run jupyter lab   # abra notebooks/02-platforms-exploration.ipynb
# defina USE_SYNTHETIC_DATA = False e coloque o CSV em data/raw/clientes.csv
```

O notebook só lê `data/raw/` e não gera arquivos derivados.

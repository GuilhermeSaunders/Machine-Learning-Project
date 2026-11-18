# 05 — Momento da previsão do modelo comportamental: o último pedido é o calote?

| | |
|---|---|
| **Autor(es)** | Guilherme |
| **Data** | 2026-11-12 |
| **Etapa** | modelo comportamental |
| **Status** | rascunho (aguarda resposta do professor) |
| **Notebook / commit** | `notebooks/sandbox/guilherme/01-last-order-check.ipynb` · branch `guilherme/last-order-check` |

## Resultado em uma frase

Os dados não mostram sinais claros de que o último pedido de cada cliente seja o calote, mas também não provam que ele é seguro; por isso o modelo comportamental exclui o último pedido dos agregados (`exclude_last_order=True`) até o professor responder.

## Pergunta e hipótese

A especificação diz que o modelo comportamental avalia "clientes ativos (compra nos últimos 30 dias)", mas não define o momento da previsão. A tabela de clientes informa **se** o cliente ficou inadimplente, não **quando** nem **em qual pedido**. Se o pedido do calote está na tabela de pedidos e entra nos agregados (atraso médio, atraso máximo, proporção de atrasos), o modelo vê a própria resposta (vazamento de dados).

- **Pergunta:** o último pedido de um cliente inadimplente é o próprio calote?
- **Hipótese:** sim, é o candidato mais provável. Se for verdade, esperamos (1) atraso do último pedido muito maior que o dos anteriores nos inadimplentes, (2) quase nenhum inadimplente sem atraso, (3) nulos de atraso no último pedido, (4) inadimplentes que param de comprar antes do fim dos dados e (5) queda grande da ROC-AUC quando o último pedido sai. As hipóteses e os limiares do veredito foram escritos antes de rodar o notebook.

## Setup

- **Dados:** `data/raw/clientes.csv` e `data/raw/pedidos.csv` (hashes SHA-256 conferidos em `docs/data-handling.md`). Entram só clientes com alvo conhecido; a verificação 5 usa apenas clientes com 2 ou mais pedidos, para os mesmos clientes serem comparados com e sem o último pedido.
- **Variáveis:** agregados por cliente (número de pedidos, atraso médio, atraso máximo, proporção de pedidos atrasados, valor médio). `valor` e `atraso` vêm em faixas e foram convertidos para o ponto médio. O "último pedido" é o de `data_entrega` mais recente (desempate pelo maior `id_pedido`).
- **Modelo e validação (verificação 5):** regressão logística com imputação pela mediana e padronização, dentro de um `Pipeline`; validação cruzada estratificada de 5 folds, `random_state=42`.
- **Métrica:** ROC-AUC.
- **Referência de comparação:** os mesmos clientes com todos os pedidos (com o último) contra sem o último.

## Resultados

Veredito automático do notebook (regras fixas, seção 9):

| Verificação | Resultado |
|---|---|
| 1. Atraso do último pedido vs. anteriores (inadimplentes) | Aponta que o último pedido **não** é o calote |
| 2. Inadimplentes sem atraso e posição do maior atraso | Inconclusivo |
| 3. Atrasos nulos | Sem sinal |
| 4. Quando os clientes pararam de comprar | Inconclusivo (sinal fraco) |
| 5. ROC-AUC com e sem o último pedido | Inconclusivo |

**Veredito geral: inconclusivo.** Os números exatos ficam no notebook, na máquina de quem o roda.

## Análise

A única pista forte (verificação 1) contraria o padrão típico de vazamento: se o último pedido fosse o calote, ele teria um atraso muito maior que os anteriores nos inadimplentes, e isso não apareceu. As demais pistas não concordam entre si, e a verificação 5, a mais direta, deu um meio-termo: tirar o último pedido muda a AUC, mas não de forma dramática.

Hipótese, não confirmada: o calote foi observado depois do último pedido da tabela, e o atraso nos pedidos anteriores é um sinal legítimo de risco. Nada nos dados permite afirmar isso.

## Limitações e riscos

- As regras do veredito são práticas, não testes estatísticos, e os limiares são arbitrários (fixados antes de olhar os dados).
- A verificação 5 usa um modelo simples e uma amostra restrita a clientes com 2 ou mais pedidos.
- "Último pedido" depende da data de entrega; empates de data são desempatados por `id_pedido`, supondo que o id cresce com o tempo.
- **Custo de excluir o último pedido sem necessidade:** perda de um pedido de histórico por cliente e, para quem tem um único pedido, nenhum histórico sobra. Esse tratamento ainda está em aberto.
- **Custo de incluí-lo se ele for o calote:** vazamento, AUC inflada e retrabalho perto da entrega. Por isso a decisão conservadora.

## Decisão e próximos passos

- [x] Pergunta enviada ao professor em 11/11 (resposta pendente).
- [ ] Manter `exclude_last_order=True` como padrão na função de agregação (SCRUM-24).
- [ ] Decidir o tratamento de clientes com um único pedido e registrá-lo na SCRUM-24.
- [ ] Na SCRUM-32/33, reportar a ROC-AUC do modelo comportamental com e sem o último pedido, como análise de sensibilidade.
- [ ] Quando o professor responder, atualizar este relatório e o parâmetro.

## Como reproduzir

```bash
uv run jupyter lab
# abrir notebooks/sandbox/guilherme/01-last-order-check.ipynb
# Kernel > Restart Kernel and Run All Cells (precisa de data/raw/ com os dois CSVs)
```

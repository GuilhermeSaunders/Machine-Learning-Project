# 04 — Exploração dos pedidos: o histórico de compras ajuda a separar os inadimplentes?

|                       |                                                                                 |
| --------------------- | ------------------------------------------------------------------------------- |
| **Autor(es)**         | Guilherme                                                                       |
| **Data**              | 2026-11-12                                                                      |
| **Etapa**             | exploração                                                                      |
| **Status**            | rascunho (aguarda revisão)            |
| **Notebook / commit** | `notebooks/04-orders-exploration.ipynb` · branch `guilherme/orders-exploration` |

## Resultado em uma frase

O atraso dos pedidos anteriores é o melhor sinal do histórico de compras (separa moderadamente quem ficou inadimplente), seguido, com sinais fracos, pelo número de pedidos e pelo valor dos pedidos; nenhum agregado separa bem o bastante para sugerir vazamento de dados.

## Pergunta e hipótese

- **Pergunta:** os agregados do histórico de pedidos de cada cliente (sem o último pedido) separam inadimplentes de bons pagadores?
- **Hipótese (escrita antes de rodar o notebook):**
  - quanto maior o atraso (`atraso_medio`, `atraso_max`, `prop_atrasos`), maior o risco, porque quem atrasou pedidos antigos tende a atrasar ou não pagar de novo;
  - quanto maior o número de pedidos (`n_pedidos`), menor o risco, porque cliente com mais histórico é cliente estabelecido;
  - o valor dos pedidos (`valor_min`, `valor_medio`, `valor_mediano`, `valor_max`) dá sinal fraco e de direção incerta.

## Setup

- **Dados:** `data/raw/clientes.csv` e `data/raw/pedidos.csv`, lidos por `credit_risk.data` (hashes SHA-256 conferidos em `docs/data-handling.md`).
- **Resumo dos pedidos:** Período coberto por `data_entrega`: de 2022-04-25 a 2026-04-01. Pedidos por cliente (mediana): 3. Proporção de clientes com um único pedido: 0,3% (entre os clientes com pedido). Proporção de pedidos com atraso maior que zero: 72,5%.
- **Variáveis:** oito agregados por cliente, calculados por `credit_risk.orders.aggregate_orders`: `n_pedidos`, `valor_min`, `valor_medio`, `valor_mediano`, `valor_max`, `atraso_medio`, `atraso_max` e `prop_atrasos`. `valor` e `atraso` chegam em faixas (`(5, 15]`) e foram convertidos para o ponto médio; números puros foram mantidos.
- **Último pedido:** o de `data_entrega` mais recente (desempate pelo maior `id_pedido`) fica **fora** dos agregados (`exclude_last_order=True`), pela decisão registrada em `05-prediction-moment.md`.
- **Quem entra:** clientes com pelo menos 2 pedidos (com um só, nada sobra depois do corte) e com o alvo conhecido.
- **Modelo e validação:** não há modelo. Cada agregado foi usado sozinho como se fosse um score, e medimos a ROC-AUC dele contra `inadimplente` (sem treino e teste, porque nada é ajustado).
- **Métrica:** ROC-AUC de cada variável isolada. Leitura pela distância a 0,5: menos de 0,03 quase não separa; de 0,03 a 0,08 separa um pouco; de 0,08 a 0,15 separa moderadamente; 0,15 ou mais separa bem e merece desconfiança. São regras práticas, definidas antes de olhar os dados.
- **Referência de comparação:** AUC de 0,5 (não separa nada).

## Resultados

| Variável                                    | O que se observou                              | Frente à hipótese                                            |
| ------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------ |
| `atraso_medio`                              | Separa moderadamente; mais atraso, maior risco | Confirma                                                     |
| `atraso_max`                                | Separa moderadamente; mais atraso, maior risco | Confirma                                                     |
| `prop_atrasos`                              | Separa um pouco; mais atrasos, maior risco     | Confirma, com sinal mais fraco que o atraso médio e o máximo |
| `n_pedidos`                                 | Separa um pouco; mais pedidos, menor risco     | Confirma                                                     |
| `valor_medio`, `valor_mediano`, `valor_max` | Separam um pouco; pedidos maiores, menor risco | Resolve a direção que estava em aberto                       |
| `valor_min`                                 | Quase não separa                               | Sinal fraco, como previsto                                   |

Os números exatos (AUC e taxas de inadimplência por quartil) estão nas saídas do notebook, que ficam na máquina de quem o executa. Este relatório traz só a leitura em palavras.

## Análise

- **O atraso é o sinal mais útil.** O que pesa é a **intensidade** do atraso (médio e máximo), mais do que a **frequência** (`prop_atrasos`). Hipótese, não testada: um cliente que atrasa poucos dias vários pedidos é menos arriscado do que um que atrasa muito, uma vez.
- **Os valores dos pedidos contam um pouco, no sentido oposto ao que ocorreria por "mais exposição":** pedidos maiores acompanham menos inadimplência. Hipótese, não testada: clientes de negócio maior são mais estáveis.
- **Nenhum agregado chegou ao nível "separa bem".** Isso é coerente com a exclusão do último pedido, mas não prova que ele era o calote; só mostra que, com ele fora, não há sinal suspeito de vazamento.
- **Sinal modesto:** o melhor agregado separa moderadamente. Não se deve esperar que o modelo comportamental supere muito o de aplicação só pelo histórico de pedidos; isso será medido na SCRUM-32.

## Limitações e riscos

- **Cada variável foi avaliada sozinha.** As variáveis de valor são muito parecidas entre si (um sinal contado quatro vezes), e `n_pedidos` pode refletir há quanto tempo o cliente existe. O modelo dirá quais acrescentam algo.
- **Só clientes com 2 ou mais pedidos.** Os clientes de um único pedido ficam fora do modelo comportamental (continuam no de aplicação). A proporção deles está no resumo dos pedidos, na seção Setup.
- **O corte do último pedido é uma hipótese** (ver `05-prediction-moment.md`). Se o professor responder que todos os pedidos valem, os agregados mudam e este relatório deve ser refeito.
- **As regras de leitura da AUC são práticas**, não testes estatísticos, e não há intervalo de confiança.
- **Pedidos sem atraso informado** ficam fora de `atraso_medio`, `atraso_max` e `prop_atrasos`, em vez de contarem como "em dia".
- **Possível vazamento:** nenhuma variável usa informação posterior ao momento da previsão, desde que o último pedido fique de fora; confira em `05-prediction-moment.md`.

## Decisão e próximos passos

- [x] Colar o resumo dos pedidos (seção 6 do notebook) no relatório.
- [ ] Usar os oito agregados como candidatos na base de treino do comportamental (SCRUM-31), com `exclude_last_order=True`.
- [ ] Na modelagem (SCRUM-32), checar a redundância entre as variáveis de valor e decidir quais manter.
- [ ] Na SCRUM-32/33, reportar a ROC-AUC com e sem o último pedido (análise de sensibilidade).
- [ ] Avaliar variáveis de recência (dias desde o penúltimo pedido, intervalo entre pedidos), que esta exploração não cobriu.

## Como reproduzir

```bash
uv run jupyter lab
# abrir notebooks/04-orders-exploration.ipynb
# Kernel > Restart Kernel and Run All Cells (precisa de data/raw/ com os dois CSVs)
```

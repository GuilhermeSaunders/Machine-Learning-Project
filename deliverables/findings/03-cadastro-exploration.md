# 03 — Taxa de inadimplência por variável de cadastro

| | |
|---|---|
| **Autor(es)** | Daniel |
| **Data** | 2026-11-10 |
| **Etapa** | exploração · tarefa SCRUM-26 (Cadastro/Receita) |
| **Status** | concluído |
| **Notebook / commit** | [05-default-rates-check.ipynb](../../notebooks/sandbox/daniel/05-default-rates-check.ipynb) · funções de variáveis em `10a8406` (PR #4) |

## Resultado em uma frase

Entre as colunas de cadastro analisadas, a idade do CNPJ é a que melhor separa os clientes (a inadimplência cai de forma contínua conforme o CNPJ fica mais antigo), seguida do segmento e da fonte; o capital social tem relação irregular e a `uf` é constante e sai do modelo. São associações, não causas, e o ganho preditivo só será medido pela ROC-AUC na validação cruzada.

## Pergunta e hipótese

- **Pergunta:** quais colunas de cadastro estão associadas a diferenças na taxa de inadimplência, e como prepará-las para o modelo?
- **Hipóteses, escritas antes de ver os resultados (seção 0 do notebook):**
  - **Idade do CNPJ:** negócios recém-abertos são mais arriscados, então a taxa cai conforme a idade aumenta.
  - **Capital social:** quem declara mais capital tem mais folga para pagar.
  - **Natureza jurídica:** sociedade limitada paga melhor do que MEI.
  - **Segmento e fonte do cliente:** sem palpite.

## Setup

- **Dados:** `data/raw/customers.csv` (SHA-256 em [data-handling.md](../../docs/data-handling.md)); 3.000 clientes, todos com alvo válido (o mesmo total da exploração Serasa); taxa geral de inadimplência de cerca de 31,3 %. Sem filtros nem amostragem.
- **Variáveis:** `segmento_cliente`, `natureza_juridica`, `fonte_cliente` e `uf` (categorias); `capital_social` e `idade_cnpj` (faixas, ordenadas pelo ponto médio com `interval_midpoint`, em [features.py](../../src/credit_risk/features.py)).
- **Método:** a taxa de um grupo é a proporção de inadimplentes nele (média do alvo 0/1). `dif_pp` é a diferença para a taxa geral, em pontos percentuais. Grupos com menos de 30 clientes aparecem em cinza e não sustentam conclusão. A margem de erro aproximada é 2·√(p·(1−p)/n), em pontos percentuais.
- **Modelo, validação e baseline:** não se aplicam (exploração).

## Resultados

### Segmento do cliente

Segmentos com 30 clientes ou mais. "Diferença maior que a margem" indica se a distância para a taxa geral supera a margem de erro aproximada.

| Segmento | Clientes | Inadimplentes | Taxa (%) | Dif. (p.p.) | Margem (± p.p.) | Diferença maior que a margem? |
|---|---|---|---|---|---|---|
| 16 | 613 | 147 | 24,0 | −7,4 | 3,4 | sim |
| 20 | 609 | 215 | 35,3 | +4,0 | 3,9 | no limite |
| 15 | 343 | 106 | 30,9 | −0,4 | 5,0 | não |
| 18 | 300 | 57 | 19,0 | −12,3 | 4,5 | sim |
| 10 | 211 | 81 | 38,4 | +7,1 | 6,7 | no limite |
| 19 | 210 | 93 | 44,3 | +13,0 | 6,9 | sim |
| 5 | 162 | 35 | 21,6 | −9,7 | 6,5 | sim |
| 9 | 94 | 42 | 44,7 | +13,3 | 10,3 | sim |
| 3 | 88 | 42 | 47,7 | +16,4 | 10,6 | sim |
| 17 | 71 | 25 | 35,2 | +3,9 | 11,3 | não |
| 11 | 59 | 29 | 49,2 | +17,8 | 13,0 | sim |
| 13 | 37 | 4 | 10,8 | −20,5 | 10,2 | sim, mas frágil (4 inadimplentes) |
| 2 | 36 | 9 | 25,0 | −6,3 | 14,4 | não |
| 4 | 32 | 9 | 28,1 | −3,2 | 15,9 | não |
| 1 | 32 | 18 | 56,2 | +24,9 | 17,5 | sim, mas frágil (32 clientes) |
| 8 | 30 | 8 | 26,7 | −4,7 | 16,2 | não |

Os segmentos 14, 7, 21, 6 e 12 têm menos de 30 clientes cada (73 no total, 20 inadimplentes, cerca de 27 %): as taxas extremas deles (de 0 % a 60 %) se anulam quando juntos e não sustentam conclusão.

![Taxa de inadimplência por segmento. Barras cinza têm menos de 30 clientes; a linha tracejada é a taxa geral.](figures/03-cadastro-exploration/segmento_cliente.png)

### Idade do CNPJ

A taxa cai de forma contínua com a idade (faixas em dias). Valores lidos do gráfico, aproximados:

- recém-abertos (até 25 dias): cerca de 57 %;
- até cerca de 1.300 dias: entre cerca de 30 % e 47 %, em geral acima ou perto da média;
- de 1.600 a 5.000 dias: entre cerca de 24 % e 29 %, abaixo da média;
- acima de 5.000 dias: cerca de 11 % e cerca de 6 %, as menores taxas.

Há pequenas oscilações no meio (por exemplo, as faixas de 250 a 350 e de 600 a 750 dias), que podem ser ruído (hipótese). Todas as faixas têm 30 clientes ou mais.

![Taxa de inadimplência por faixa de idade do CNPJ, em dias.](figures/03-cadastro-exploration/idade_cnpj.png)

### Capital social

A relação é irregular. Valores lidos do gráfico, aproximados:

- faixas mais baixas: acima ou perto da média, com o pico (cerca de 54 %) na faixa de 1 a 200; a faixa de 0 a 1 fica abaixo desse pico;
- faixas intermediárias (de 8.000 a 70.000): abaixo da média, entre cerca de 26 % e 30 %, e cerca de 21 % na faixa de 70.000 a 100.000;
- faixas mais altas (de 100.000 a 1.000.000): voltam a subir, entre cerca de 33 % e 36 %;
- as duas últimas faixas aparecem sem barra: taxa zero ou valor ausente (hipótese: poucos clientes; conferir na tabela do notebook).

![Taxa de inadimplência por faixa de capital social.](figures/03-cadastro-exploration/capital_social.png)

### Fonte do cliente

| Fonte | Taxa (aprox.) | Leitura |
|---|---|---|
| Fonte 1 | cerca de 27 % | abaixo da média |
| Fonte 5 | cerca de 37 % | acima da média |
| Fonte 2 | cerca de 50 % | bem acima da média |
| Fontes 3 e 4 | cerca de 29 % e 50 % | menos de 30 clientes; sem conclusão |

![Taxa de inadimplência por fonte do cliente.](figures/03-cadastro-exploration/fonte_cliente.png)

### Natureza jurídica

Só dois grupos têm 30 clientes ou mais: o empresário individual (213-5) fica um pouco acima da média, e a sociedade empresária limitada (206-2) fica abaixo dela. Os outros três grupos (230-5, 224-0 e 205-4) têm menos de 30 clientes e taxas extremas, do zero a perto de 100 %. Na figura, os rótulos longos comprimem a área das barras; a tabela do notebook traz os valores.

![Taxa de inadimplência por natureza jurídica. Os rótulos longos comprimem a área das barras.](figures/03-cadastro-exploration/natureza_juridica.png)

### UF

Há um único valor na base. A taxa do grupo é a taxa geral, e a coluna não separa ninguém.

## Análise

- **Idade do CNPJ (hipótese confirmada):** é o sinal mais claro. A tendência é contínua e coincide com o padrão que a Praso descreve no desafio.
- **Segmento (sem palpite prévio):** os segmentos grandes se separam da média, com vários acima e vários abaixo. Os resultados mais firmes vêm dos segmentos com mais clientes (16, 18, 5, 19, 3 e 11); os dos segmentos 13 e 1 vêm de poucos clientes ou poucos inadimplentes e são frágeis.
- **Fonte (sem palpite prévio):** a fonte parece separar os clientes, e a Fonte 2 se destaca. Hipótese: canais diferentes atraem perfis diferentes de risco; os dados não mostram o motivo.
- **Natureza jurídica (hipótese confirmada, com ressalva):** a sociedade limitada paga melhor que o empresário individual. Hipótese: os MEIs estão no grupo 213-5, mas não verificamos que todos os 213-5 sejam MEI.
- **Capital social (hipótese parcialmente confirmada):** vale para capitais baixas e intermediárias, mas não para as mais altas, onde a taxa sobe de novo. Hipótese para a faixa de 0 a 1: valor simbólico, sem relação com o caixa real.
- **O que surpreendeu:** o capital social não tem tendência simples, ao contrário da idade.

## Limitações e riscos

- **Associação não é causa.** Tudo aqui descreve diferenças entre grupos.
- **Variáveis relacionadas.** Idade do CNPJ e capital social podem estar relacionados (hipótese: empresas novas declaram menos capital), então parte do efeito de uma pode ser da outra.
- **Poucos clientes.** Há segmentos, fontes, naturezas e faixas com menos de 30 clientes, e a margem de erro de vários grupos com 30 a 100 clientes é grande.
- **Comparações múltiplas.** Com 16 segmentos comparados, é de se esperar cerca de uma diferença "significativa" só por acaso; os segmentos no limite (20 e 10) merecem cautela.
- **Aproximação.** A margem de erro usa a aproximação normal, que é ruim com poucos inadimplentes (segmento 13).
- **Base inteira.** A exploração usa todos os clientes. No modelo, qualquer estatística calculada com o alvo (por exemplo, quais categorias são raras) deve ser ajustada só no treino de cada fold, para evitar vazamento.
- **Um único estado.** Como a `uf` é constante, o modelo pode não se aplicar a outros estados.
- **Escopo.** Este relatório não traz taxas por CNAE, município nem capital × interior; essas funções foram conferidas só quanto à cobertura dos dados.

## Decisão e próximos passos

- [ ] **Idade do CNPJ:** usar como número, pelo ponto médio da faixa.
- [ ] **Segmento, fonte e natureza jurídica:** agrupar categorias raras com `RareCategoryGrouper` (no treino) e codificar.
- [ ] **Capital social:** usar, esperando contribuição menor; testar se modelos de árvore capturam melhor a relação irregular (hipótese, a confirmar na SCRUM-33).
- [ ] **`uf`:** remover do modelo.
- [ ] **Capital × interior e `municipio` agrupado:** usar só um dos dois (SCRUM-32).
- [ ] **Importância das variáveis:** medir com a ROC-AUC de cada variável sozinha, os pesos da regressão logística e a importância por permutação (SCRUM-32).
- [ ] **Revisão:** Guilherme.

## Como reproduzir

```bash
uv run jupyter lab   # abrir notebooks/sandbox/daniel/05-default-rates-check.ipynb
# Kernel → Restart Kernel and Run All Cells (com SAVE_FIGURES = True, regera os PNGs)
```

Depende de `data/raw/customers.csv` e das funções de [features.py](../../src/credit_risk/features.py) (PR #4).

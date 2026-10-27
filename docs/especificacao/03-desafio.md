# Desafio

> Contexto em [01-contexto.md](01-contexto.md), dados em [02-dados.md](02-dados.md), sugestões em [04-sugestoes.md](04-sugestoes.md).

## Exploração

Antes de começar a desenvolver os modelos preditivos, entenda os dados mais a fundo! Reflita sobre o que cada dado significa e o que você espera encontrar ao analisá-los. Por exemplo, você espera que a inadimplência de clientes negativados na Serasa seja maior ou menor do que a média? É recomendado gerar alguns gráficos para analisar as variáveis listadas VS a inadimplência.

Exemplo dado pela Praso: **Gráfico 1.** Taxa de inadimplência por intervalo de idade do CNPJ. É possível observar uma tendência clara de redução de inadimplência em estabelecimentos mais antigos, especialmente com mais de 2.400 dias (6,5 anos).

## Modelagem

### 1. Modelo de aplicação / Avaliação de clientes novos

Entender a probabilidade de um novo cliente (que acabou de se cadastrar na Praso) ficar inadimplente.

- **Variáveis permitidas:** apenas as que temos antes de o cliente se cadastrar (ex.: dados públicos da Receita Federal, dados de crédito da Serasa e dados de plataformas de venda, como o iFood).
- **Utilidade:** decidir para quais clientes conceder crédito, de forma a minimizar o prejuízo financeiro consequente da inadimplência e maximizar o número de clientes comprando.

### 2. Modelo comportamental / Avaliação de clientes recorrentes

Entender a probabilidade de um cliente ativo (que fez compra nos últimos 30 dias) ficar inadimplente.

- **Variáveis permitidas:** as mesmas do modelo de aplicação, mais o histórico de compras do cliente (ex.: quantos pedidos ele já fez, em quantos ele atrasou, qual foi o atraso médio etc.).
- **Como construir:** gerar variáveis agregadas a partir do histórico de compras dos clientes e uni-las aos dados de clientes, nos quais é possível identificar quem ficou inadimplente e quem não.

### Métrica

ROC-AUC (ver [01-contexto.md](01-contexto.md)).

## Aplicação

Agora que você tem um modelo para avaliar o risco dos clientes, como você faria para construir uma política de crédito na Praso?

- O que você levaria em conta, além do risco, na hora de decidir se aprova ou não um cliente?
- Como você incluiria o componente comportamental na sua política?

*O objetivo aqui não é construir um modelo ou uma política na prática e com números, mas sim discutir por escrito como você aplicaria o que você construiu no cenário prático da Praso!*

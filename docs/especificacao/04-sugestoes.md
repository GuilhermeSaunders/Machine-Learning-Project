# Sugestões

> Sugestões da Praso. Contexto em [01-contexto.md](01-contexto.md), dados em [02-dados.md](02-dados.md), desafio em [03-desafio.md](03-desafio.md).

## Exploração

- Em variáveis contínuas, extraia métricas como mínima, máxima, mediana, variância, moda etc. Histogramas podem ser úteis para visualização dos dados!
- Em variáveis categóricas, tente agrupar os dados por valores.
- Em ambos os casos, compare sempre com a inadimplência. Por exemplo, analise se a inadimplência de padarias é maior ou menor que a inadimplência de hotéis.

## Variáveis em intervalos

Algumas variáveis contínuas (ex.: `idade_cnpj`) foram transformadas em intervalos (ex.: `(150-250]`) para a proteção e a segurança dos dados dos clientes da Praso. Na hora de analisá-las e utilizá-las no modelo, pode ser interessante transformá-las em variáveis contínuas, usando o ponto médio do intervalo como valor.

## Novas variáveis (feature engineering)

- **Nulos:** a partir de colunas com dados nulos, gere booleanas indicando se o dado existe ou não. No caso de `ifood_contagem_avaliacoes`, a variável indicaria se o cliente está ou não no iFood.
- **Municípios:** considere agrupar em novas variáveis, por exemplo capitais, regiões metropolitanas e interior, ou por número de habitantes.
- **`cnae_codigo`:** variável interessante, mas que precisa de tratamento. É possível quebrar um código CNAE em divisão, grupo, classe e subclasse. Por exemplo, o CNAE 56.11-2-04 pode ser quebrado na divisão 56, no grupo 56.11, na classe 56.11-2 e na subclasse 56.11-2-04.
- **`serasa_credores`:** também interessante, mas é uma lista de credores. Por exemplo, um cliente pode dever para "Alimentos e Bebidas, Alimentos e Bebidas, Alimentos e Bebidas" (3 empresas diferentes de Alimentos e Bebidas), enquanto outro pode dever para "Alimentos e Bebidas, Distribuição" (2 empresas, uma de cada segmento).

## Modelo comportamental

Agregue dados para formar novas variáveis a nível cliente:

- **Valor do pedido:** calcule o valor mínimo, médio, mediano e máximo de cada cliente. Avalie cada uma dessas variáveis VS a inadimplência.
- **Atraso dos pedidos:** além de métricas básicas, calcule a proporção de pedidos em que o cliente atrasa para pagar (0-100%).

## Cuidados e modelos

- Tome cuidado com **overfitting**, especialmente ao trabalhar com variáveis categóricas que têm baixa representatividade (ex.: municípios com poucos clientes).
- Teste modelos diferentes. Nem sempre um XGBoost vai ser melhor do que uma regressão logística tradicional!
- Divirta-se! Você está trabalhando com dados reais de uma startup brasileira que começou aqui em Pernambuco. Se você curtir esse tipo de desafio, você pode curtir trabalhar nela também!

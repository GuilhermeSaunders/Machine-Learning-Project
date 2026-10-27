# Dados

> Os CSVs foram fornecidos pela Praso sob termo de confidencialidade e **não são versionados** neste repositório. Veja o [README](../../README.md) para saber onde colocá-los (`data/`).

Há duas tabelas, ligadas por `id_cliente`.

## Aplicação — Clientes

Dados disponíveis **antes** de o cliente se cadastrar (Receita Federal, Serasa, iFood, Google Maps), mais o alvo `inadimplente`.

| Coluna | Descrição |
|---|---|
| `id_cliente` | Identificador único do cliente (útil para fazer um JOIN na tabela de pedidos). |
| `uf` | Unidade da Federação (ex.: PE). |
| `municipio` | Município (ex.: RECIFE). |
| `segmento_cliente` | Segmento do estabelecimento (ex.: Padaria). Os dados estão anonimizados entre Segmento 1-21. |
| `natureza_juridica` | Regime jurídico que define como uma empresa é reconhecida pela lei, e como ela será organizada, gerida e tratada pelo sistema jurídico (ex.: 213-5 - Empresário (Individual)). |
| `fonte_cliente` | Por qual fonte o cliente foi adquirido (ex.: indicação de um amigo ou time de vendas). Os dados estão anonimizados entre Fonte 1-5. |
| `cnae_codigo` | Código da atividade econômica principal, identificado por um número (ex.: 56.11-2-01). O código foi anonimizado, porém a hierarquia e a estrutura de informações foram mantidas em todos os níveis do CNAE (ex.: 56.11-2-01 foi trocado para 77.12-5-08). |
| `capital_social` | Valor investido pelos sócios de uma empresa para que ela possa funcionar e se manter. |
| `idade_cnpj` | Dias desde a abertura do CNPJ na Secretaria da Fazenda até o cadastro na Praso. |
| `serasa_contagem_negativacoes` | Número total de negativações. Negativação é um registro formal da inadimplência de uma pessoa física ou jurídica em sistemas de proteção ao crédito, como a Serasa. |
| `serasa_contagem_protestos` | Número total de protestos. Protesto é um registro formal da inadimplência de uma pessoa física ou jurídica em um cartório. |
| `serasa_credores` | Até 5 empresas diferentes para as quais o cliente deve. Se o cliente dever para mais de 5 empresas diferentes, as 5 mais recentes serão exibidas. Os dados estão anonimizados, identificando apenas o segmento de cada um dos credores (ex.: Comércio). Se o cliente não deve para outra empresa, o campo é nulo. |
| `serasa_socio_tem_negativacao` | Booleana: algum sócio do estabelecimento tem (1) ou não tem (0) negativação na Serasa. |
| `ifood_contagem_avaliacoes` | Número total de avaliações no iFood. Se o estabelecimento não está no iFood, o campo é nulo. |
| `ifood_faixa_preco` | Faixa de preço no iFood (ex.: $$$). Se o estabelecimento não está no iFood, o campo é nulo. |
| `google_maps_avaliacao` | Avaliação/nota no Google Maps (0-5). Se o estabelecimento não está no Google Maps, o campo é nulo. |
| `google_maps_contagem_avaliacoes` | Número total de avaliações no Google Maps. Se o estabelecimento não está no Google Maps, o campo é nulo. |
| `google_maps_tem_website` | Booleana: tem (1) ou não tem (0) site associado no Google Maps. Se o estabelecimento não está no Google Maps, o campo é nulo. |
| `inadimplente` | **Alvo.** Se o cliente ficou inadimplente (1) ou não (0). |

## Comportamental — Pedidos

Histórico de compras, usado no modelo comportamental.

| Coluna | Descrição |
|---|---|
| `id_pedido` | Identificador único do pedido. |
| `id_cliente` | Identificador único do cliente (útil para fazer um JOIN na tabela de clientes). |
| `valor` | Valor das mercadorias pedidas pelo cliente, excluindo cupons de desconto. |
| `atraso` | Número de dias que o cliente atrasou para pagar um pedido em comparação ao prazo de pagamento original. Se o valor é 0, o cliente não atrasou. |
| `data_entrega` | Data em que o pedido foi entregue para o cliente pela logística da Praso. |

# Contexto: Previsão de Inadimplência

> Especificação original fornecida pela Praso. Este arquivo cobre o contexto de negócio; os dados estão em [02-data.md](02-data.md), o desafio em [03-challenge.md](03-challenge.md) e as sugestões em [04-suggestions.md](04-suggestions.md).

## O problema do ciclo de caixa

Uma das principais dores do pequeno varejista é o ciclo de caixa. O ciclo de caixa é o tempo médio que uma empresa leva para transformar os seus gastos em receita (ou as suas compras em vendas). Quanto menor o ciclo de caixa, melhor, pois o caixa (dinheiro) fica menos tempo preso no estoque ou à espera de ser recebido como pagamento. Um ciclo de caixa negativo implica que a empresa só precisa pagar os seus fornecedores após receber todo o dinheiro de suas vendas.

O ciclo de caixa é calculado como **(PME + PMR) − PMP**, em que:

- **PME (prazo médio de estocagem):** tempo médio que os produtos ficam armazenados antes de serem vendidos;
- **PMR (prazo médio de recebimento):** tempo médio que a empresa leva para receber o pagamento dos seus clientes;
- **PMP (prazo médio de pagamento):** tempo médio que a empresa tem para pagar os seus fornecedores.

No mercado atual, a grande maioria dos varejistas compra à vista em atacados ou na CEASA (ou seja, *PMP = 0*) e alguns têm acesso a prazo de pagamento com fornecedores, ou seja, podem pagar alguns dias após receberem as mercadorias que compraram. Em média, um fornecedor leva 2-14 dias para avaliar o "crédito" de um varejista, ou seja, decidir se vai oferecer prazo de pagamento ou não. Essa avaliação é feita porque, uma vez que um comprador recebe as mercadorias, ele pode simplesmente não pagar, seja ele mal-intencionado ou não, e gerar grandes prejuízos financeiros para o fornecedor. Esses fornecedores tradicionais também exigem que os varejistas comprem um volume mínimo de mercadorias, o que aumenta o *PME*.

## A Praso

A Praso se propôs a resolver a dor de ciclo de caixa de pequenos empreendedores. Além de não exigir um volume mínimo para a compra, a Praso desburocratizou o crédito de varejistas com uma análise instantânea no momento do cadastro no aplicativo. Para fazer isso, a Praso desenvolveu um modelo de crédito proprietário, que a partir do CNPJ de um estabelecimento puxa informações de diversas APIs e calcula um score de risco para um determinado cliente.

## Score de crédito

O score de risco de um varejista é uma estimativa da probabilidade de esse cliente ficar "inadimplente", ou seja, não pagar pelas mercadorias que recebeu (ex.: score de 0.1 corresponde a 10% de chance de inadimplência).

A escolha de a partir de qual score de risco conceder ou não crédito é uma escolha estratégica do negócio, que leva em conta metas de lucro e de aquisição de novos clientes. Portanto, o importante para o modelo é **ordenar bem os clientes**, isto é, garantir que o score de risco de um cliente que ficou inadimplente é maior que o score de um cliente que não ficou inadimplente.

Para medir a qualidade do modelo, usamos o **ROC-AUC**.

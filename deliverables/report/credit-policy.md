# Política de crédito da Praso

| | |
|---|---|
| **Autor(es)** | Matheus + Lucas (clientes novos), Guilherme + Daniel (clientes recorrentes); união: Daniel |
| **Data** | 2026-11-19 |
| **Tarefa** | SCRUM-34, SCRUM-35 e SCRUM-36 |
| **Status** | rascunho da união. A seção 2 espera o texto da SCRUM-34 |

<!--
NOTAS DE UNIÃO (apagar antes da entrega)
- Seção 2: texto da SCRUM-34 ainda não existe. Colar aqui quando chegar e conferir o checklist abaixo.
- Seções 3 a 5: vêm de `credit-policy-behavioral.md` (PR #16). As seções 4 e 5 ainda precisam
  receber os itens específicos de clientes novos.
- Ajustes da revisão do #16 já aplicados na seção 3: "informação de crédito muito valiosa" (3.1),
  "um pouco melhor" com a condição da população (3.1), mínimo de 2 pedidos como escolha a validar
  (3.2, item 2) e histórico antigo pesando menos como hipótese (3.2, item 5).
- Depois da união, `credit-policy-behavioral.md` pode ser removido para não haver duas versões.
-->

> O desafio pede uma discussão por escrito, sem política numérica. Os cortes de score (a partir de quanto risco recusar, reduzir limite, encurtar prazo ou bloquear) são uma escolha estratégica da Praso, que equilibra metas de lucro e de crescimento. Aqui descrevemos **como** os dois modelos entrariam nessas decisões, não **onde** ficam os cortes.

## 1. Visão geral: dois modelos, uma política

A Praso decide crédito em dois momentos diferentes, e cada um tem o seu modelo:

| Momento | Quem é o cliente | O que se sabe | Modelo |
|---|---|---|---|
| Antes do primeiro pedido | Cliente novo | Só dados externos e de cadastro (Receita, Serasa, iFood, Google Maps) | Aplicação |
| Depois de comprar | Cliente recorrente | Os mesmos dados, mais o histórico de pagamento na própria Praso | Comportamental |

O desafio faz duas perguntas, e o texto responde a cada uma:

1. **O que levar em conta, além do risco, ao aprovar um cliente?** Seções 2 e 4.
2. **Como incluir o componente comportamental?** Seção 3.

Os dois modelos medem o risco com a mesma métrica (ROC-AUC, que avalia a ordenação dos clientes). A política é o que transforma essa ordem em decisões.

## 2. Clientes novos (modelo de aplicação)

<!-- PENDENTE: texto da SCRUM-34 (Lucas e Matheus). Colar aqui. -->

**[A PREENCHER — SCRUM-34]**

Pontos que a seção deve cobrir, para a união ficar equilibrada com a seção 3:

- Como o score de aplicação vira decisão para quem acabou de se cadastrar (aprovar, recusar, limite e prazo iniciais).
- Por que o limite inicial deve ser conservador, já que ainda não há histórico.
- O que fazer com as faixas intermediárias do score (aprovar com limite menor, pedir mais informação, pagamento antecipado nos primeiros pedidos).
- O que considerar além do risco ao aprovar (perda esperada, valor do cliente, crescimento, concentração).
- As limitações do modelo de aplicação, com o resultado da comparação de algoritmos (SCRUM-29 e 30).

## 3. Clientes recorrentes (modelo comportamental)

*Texto da SCRUM-35 (PR #16), com 4 ajustes de redação da revisão (ver notas no início).*

### 3.1. O que o modelo comportamental acrescenta

O modelo de aplicação decide o crédito de quem acabou de se cadastrar, só com o que se sabe antes do primeiro pedido (Receita, Serasa, iFood e Google Maps). Depois que o cliente começa a comprar, a Praso passa a ter uma informação de crédito muito valiosa sobre ele: **como ele paga a própria Praso**.

O modelo comportamental soma esse histórico às variáveis de aplicação: número de pedidos, valores e, principalmente, a **intensidade dos atrasos**, que foi o sinal mais forte da exploração (relatório 04). Na nossa validação, ele ordena os clientes recorrentes um pouco melhor do que as variáveis de aplicação sozinhas (relatório 06). O ganho é moderado (+0,041 de ROC-AUC) e vale para clientes com 2 pedidos ou mais, sem usar o último pedido. Por isso, para quem já tem histórico, ele deve ser o **score principal**.

### 3.2. Como os dois modelos convivem ao longo da vida do cliente

1. **Cadastro.** O modelo de aplicação decide se o cliente recebe crédito e com qual limite e prazo iniciais. Como ainda não há histórico, esse limite deve ser conservador.
2. **Primeiros pedidos.** Com um pedido só, consideramos que não há histórico suficiente: o nosso modelo comportamental foi treinado com clientes de 2 pedidos ou mais. Esse mínimo é uma escolha nossa, não um limite comprovado de quando o histórico basta, e deve ser validado. Nesse período vale o score de aplicação, junto com regras simples (por exemplo, não liberar um novo pedido com um pagamento atrasado em aberto).
3. **Cliente recorrente.** A partir do histórico mínimo, o score comportamental passa a decidir limite, prazo e bloqueio. Como ele já inclui as variáveis de aplicação, não é preciso combinar dois scores: o comportamental *contém* o de aplicação e acrescenta o histórico.
4. **Atualização contínua.** O score é recalculado a cada pedido pago ou vencido e periodicamente, com os dados da Serasa reconsultados. Assim, o limite acompanha o cliente: sobe quando ele paga bem e cai quando ele começa a atrasar ou é negativado.
5. **Cliente que some e volta.** O desafio define "ativo" como quem comprou nos últimos 30 dias. Depois de muito tempo sem comprar, o histórico envelhece e a situação do negócio pode ter mudado. Na volta, o cliente é reavaliado com os dados de aplicação atualizados e o histórico antigo pesa menos (por exemplo, com um limite de retorno mais próximo do inicial). Essa é uma hipótese razoável, mas não a testamos: nossos resultados não mostram quanto o histórico antigo perde valor.

### 3.3. Como o score vira decisão

O score ordena os clientes por risco. A Praso agrupa essa ordem em faixas e associa a cada faixa uma ação. Como ilustração, sem números:

| Faixa de risco | Limite | Prazo | Outras ações |
|---|---|---|---|
| Baixo | Aumenta aos poucos ("escada"), conforme os pedidos são pagos | Pode alongar | Menos atrito, ofertas e condições melhores |
| Médio | Mantém | Mantém | Acompanhamento |
| Alto | Reduz | Encurta | Pagamento à vista ou antecipado no próximo pedido; contato de cobrança preventiva |
| Muito alto ou atraso grave em aberto | Bloqueia novos pedidos a prazo | — | Só volta a comprar a prazo depois de quitar o que deve |

Três princípios orientam a tabela:

- **Regras duras e score se complementam.** Um pagamento muito atrasado em aberto bloqueia novos pedidos a prazo, qualquer que seja o score. O modelo cuida da zona cinzenta: quem ainda paga, mas está piorando.
- **Ajustar antes de bloquear.** O produto da Praso é o prazo, que encurta o ciclo de caixa do varejista. Encurtar o prazo ou reduzir o limite protege a Praso sem perder o cliente, enquanto o bloqueio é o último recurso.
- **Subir devagar, descer rápido.** Um aumento de limite só depois de pedidos pagos limita a exposição a quem ainda está provando que paga. Uma redução rápida, quando os atrasos começam, corta a perda antes do calote.

## 4. O que considerar além do risco

*Base: seção 4 da SCRUM-35. Acrescentar os itens que valem para clientes novos.*

- **Perda esperada, não só probabilidade.** O que importa é o risco vezes a exposição (o limite em aberto). Um cliente de risco médio com limite pequeno pode custar menos do que um de risco baixo com limite muito alto. Para isso, o score precisa ser **calibrado**: a ROC-AUC mede só a ordenação, não se o "10% de chance" é mesmo 10%.
- **Valor do cliente.** Frequência de compra, margem e potencial de crescimento. Bloquear um bom cliente por excesso de cautela também custa: é receita perdida, e ele pode ir para a concorrência.
- **Concentração.** Exposição grande em um mesmo segmento, cidade ou região aumenta o risco de perdas ao mesmo tempo (por exemplo, numa crise local).
- **Explicabilidade.** A regressão logística, o modelo escolhido no comportamental, permite dizer ao cliente e à equipe por que o limite mudou (por exemplo, "os atrasos recentes aumentaram"). Isso facilita a cobrança e a confiança no sistema.

<!-- PENDENTE: itens específicos de clientes novos (SCRUM-34), por exemplo o custo de recusar um bom cliente que ainda não tem histórico. -->

## 5. Cuidados para aplicar os modelos

*Base: seção 5 da SCRUM-35. Acrescentar os cuidados do modelo de aplicação.*

- **Usar só o que já se sabe no momento da decisão.** Em produção, os agregados devem usar apenas pedidos já pagos ou vencidos. O atraso de um pedido que ainda não venceu é desconhecido e não pode entrar como "em dia". É a mesma preocupação com vazamento que nos levou a tirar o último pedido no treino (relatório 05).
- **A ordenação é modesta.** O modelo ordena melhor que o acaso e melhor que só os dados de aplicação, mas está longe de separar perfeitamente. Por isso ele não deve ser o único critério: regras duras e revisão humana continuam valendo para os limites mais altos.
- **Viés de seleção.** O modelo só aprende com clientes que receberam crédito. Quem foi bloqueado não gera histórico, e o modelo nunca descobre se o bloqueio estava certo. Uma pequena parcela de decisões fora da regra (um grupo de controle) ajuda a medir isso.
- **A política muda o comportamento.** Reduzir o limite ou o prazo pode, por si só, alterar como o cliente paga. Por isso a taxa de inadimplência e a ROC-AUC por faixa devem ser acompanhadas mês a mês, e o modelo retreinado quando o desempenho cair.
- **Momento da previsão em aberto.** Treinamos com uma hipótese conservadora sobre o último pedido de cada cliente. Se a Praso confirmar como a inadimplência foi registrada, o modelo deve ser refeito com a definição correta antes de ir para produção.

<!-- PENDENTE: cuidados do modelo de aplicação (SCRUM-34). -->

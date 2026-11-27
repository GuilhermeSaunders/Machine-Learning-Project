# Política de crédito: componente comportamental (clientes recorrentes)

| | |
|---|---|
| **Autor(es)** | Guilherme (revisão: Daniel) |
| **Data** | 2026-11-18 |
| **Tarefa** | SCRUM-35 |
| **Status** | rascunho. Em 20/11, troca com Matheus + Lucas (parte de aplicação) e união em uma seção única (SCRUM-36) |

> O desafio pede uma discussão por escrito, sem política numérica. Os cortes de score (a partir de quanto risco reduzir limite, encurtar prazo ou bloquear) são uma escolha estratégica da Praso, que equilibra metas de lucro e de crescimento. Aqui descrevemos **como** o modelo comportamental entraria nessas decisões, não **onde** ficam os cortes.

## 1. O que o modelo comportamental acrescenta

O modelo de aplicação decide o crédito de quem acabou de se cadastrar, só com o que se sabe antes do primeiro pedido (Receita, Serasa, iFood e Google Maps). Depois que o cliente começa a comprar, a Praso passa a ter a melhor informação de crédito que existe sobre ele: **como ele paga a própria Praso**.

O modelo comportamental soma esse histórico às variáveis de aplicação: número de pedidos, valores e, principalmente, a **intensidade dos atrasos**, que foi o sinal mais forte da exploração (relatório 04). Na nossa validação, ele ordena os clientes recorrentes melhor do que as variáveis de aplicação sozinhas (relatório 06). Por isso, para quem já tem histórico, ele deve ser o **score principal**.

## 2. Como os dois modelos convivem ao longo da vida do cliente

As ROC-AUCs gerais medem populações diferentes. A avaliação de aplicação inclui toda a base de
clientes, enquanto a comportamental inclui só quem tem pelo menos dois pedidos. A evidência para
usar o histórico com clientes recorrentes vem da [comparação do relatório 06](../findings/06-behavioral-models.md),
na qual ambos os conjuntos de variáveis são avaliados no mesmo grupo e nos mesmos folds.

1. **Cadastro.** O modelo de aplicação decide se o cliente recebe crédito e com qual limite e prazo iniciais. Como ainda não há histórico, esse limite deve ser conservador.
2. **Primeiros pedidos.** Com um pedido só, não há histórico suficiente: o nosso modelo comportamental foi treinado com clientes de 2 pedidos ou mais. Nesse período vale o score de aplicação, junto com regras simples (por exemplo, não liberar um novo pedido com um pagamento atrasado em aberto).
3. **Cliente recorrente.** A partir do histórico mínimo, o score comportamental passa a decidir limite, prazo e bloqueio. Como ele já inclui as variáveis de aplicação, não é preciso combinar dois scores: o comportamental *contém* o de aplicação e acrescenta o histórico.
4. **Atualização contínua.** O score é recalculado a cada pedido pago ou vencido e periodicamente, com os dados da Serasa reconsultados. Assim, o limite acompanha o cliente: sobe quando ele paga bem e cai quando ele começa a atrasar ou é negativado.
5. **Cliente que some e volta.** O desafio define "ativo" como quem comprou nos últimos 30 dias. Depois de muito tempo sem comprar, o histórico envelhece e a situação do negócio pode ter mudado. Na volta, o cliente é reavaliado com os dados de aplicação atualizados e o histórico antigo pesa menos (por exemplo, com um limite de retorno mais próximo do inicial).

## 3. Como o score vira decisão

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

- **Perda esperada, não só probabilidade.** O que importa é o risco vezes a exposição (o limite em aberto). Um cliente de risco médio com limite pequeno pode custar menos do que um de risco baixo com limite muito alto. Para isso, o score precisa ser **calibrado**: a ROC-AUC mede só a ordenação, não se o "10% de chance" é mesmo 10%.
- **Valor do cliente.** Frequência de compra, margem e potencial de crescimento. Bloquear um bom cliente por excesso de cautela também custa: é receita perdida, e ele pode ir para a concorrência.
- **Concentração.** Exposição grande em um mesmo segmento, cidade ou região aumenta o risco de perdas ao mesmo tempo (por exemplo, numa crise local).
- **Explicabilidade.** A regressão logística, o modelo escolhido, permite dizer ao cliente e à equipe por que o limite mudou (por exemplo, "os atrasos recentes aumentaram"). Isso facilita a cobrança e a confiança no sistema.

## 5. Cuidados para aplicar o modelo

- **Usar só o que já se sabe no momento da decisão.** Em produção, os agregados devem usar apenas pedidos já pagos ou vencidos. O atraso de um pedido que ainda não venceu é desconhecido e não pode entrar como "em dia". É a mesma preocupação com vazamento que nos levou a tirar o último pedido no treino (relatório 05).
- **A ordenação é modesta.** O modelo ordena melhor que o acaso e melhor que só os dados de aplicação, mas está longe de separar perfeitamente. Por isso ele não deve ser o único critério: regras duras e revisão humana continuam valendo para os limites mais altos.
- **Viés de seleção.** O modelo só aprende com clientes que receberam crédito. Quem foi bloqueado não gera histórico, e o modelo nunca descobre se o bloqueio estava certo. Uma pequena parcela de decisões fora da regra (um grupo de controle) ajuda a medir isso.
- **A política muda o comportamento.** Reduzir o limite ou o prazo pode, por si só, alterar como o cliente paga. Por isso a taxa de inadimplência e a ROC-AUC por faixa devem ser acompanhadas mês a mês, e o modelo retreinado quando o desempenho cair.
- **Momento da previsão em aberto.** Treinamos com uma hipótese conservadora sobre o último pedido de cada cliente. Se a Praso confirmar como a inadimplência foi registrada, o modelo deve ser refeito com a definição correta antes de ir para produção.

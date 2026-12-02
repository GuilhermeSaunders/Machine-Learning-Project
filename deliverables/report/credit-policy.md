# Política de crédito da Praso

| | |
|---|---|
| **Autor(es)** | Daniel (clientes novos, revisão: Matheus), Guilherme + Daniel (clientes recorrentes); união: Daniel |
| **Data** | 2026-12-01 |
| **Tarefa** | SCRUM-34, SCRUM-35 e SCRUM-36 |
| **Status** | versão unida. Os números das seções 2, 3 e 5 vêm da validação repetida do relatório final, reproduzida no relatório 09 |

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

### 2.1. O que o modelo de aplicação faz

Os valores desta seção vêm da validação cruzada repetida (5 folds × 10 repetições, com o CSV oficial), a mesma do relatório final. O código e os números estão no relatório 09.

Quando um varejista se cadastra, a Praso ainda não tem histórico de pagamento dele na plataforma. O modelo de aplicação usa dados disponíveis **antes do cadastro**, como idade do CNPJ, segmento, fonte, natureza jurídica, negativações da Serasa e informações de presença e avaliações nas plataformas (relatórios 01 a 03).

Na nossa validação, a Random Forest (500 árvores, folha mínima de 5 clientes) chegou a ROC-AUC de 0,763, contra 0,744 da regressão logística, e ficou à frente em 47 dos 50 folds (p = 0,002 no teste t corrigido). O XGBoost (0,766) empatou com ela (p = 0,55). Pela regra de escolha, um algoritmo mais complexo só entra se superar o mais simples com diferença significativa; por isso ficamos com a Random Forest. Ela ordena os clientes de forma útil, mas não perfeita: separa a maior parte dos pares "inadimplente × adimplente", e não todos. Por isso o score orienta a decisão de crédito, em conjunto com as regras da política e a revisão humana.

### 2.2. Como o score vira decisão

Sem números de corte, a lógica é a mesma da seção 3.3, com uma diferença: como ainda não há histórico, o objetivo é **limitar o que se arrisca enquanto o cliente prova que paga**.

| Faixa de risco | Decisão no cadastro |
|---|---|
| Baixo | Aprova, com limite e prazo iniciais padrão |
| Médio | Aprova com limite menor ou prazo mais curto, e acompanha os primeiros pedidos de perto |
| Alto | Aprova só com pagamento antecipado ou à vista nos primeiros pedidos, ou pede mais informação (por exemplo, uma consulta adicional) |
| Muito alto | Não aprova crédito a prazo no cadastro. O cliente pode comprar à vista e ser reavaliado depois |

Três ideias orientam a tabela:

- **Recusar custa caro, e recusar errado custa mais que parece.** Um bom cliente recusado não gera histórico, e o modelo nunca descobre que errou (ver viés de seleção, na seção 5). Por isso, na faixa alta, vale preferir uma condição mais segura (pagamento antecipado, limite pequeno) a um "não" seco.
- **Limite inicial conservador.** Com um modelo de ordenação moderada e sem histórico, o limite do primeiro pedido deve ser pequeno e subir só conforme os pedidos são pagos. É a mesma "escada" da seção 3.3.
- **Passagem para o comportamental.** Quando o cliente acumula histórico suficiente, o score comportamental assume (seção 3.2). O modelo de aplicação continua útil para quem ainda tem poucos pedidos e para reavaliar quem volta depois de muito tempo.

### 2.3. O que o modelo não sabe

- **Só enxerga o que foi cadastrado e consultado.** Dados de cadastro e de bureau dizem pouco sobre o comportamento de pagamento, e o ganho sobre o acaso é moderado.
- **Explicabilidade.** O modelo de árvores (Random Forest) ordena melhor que a regressão logística, mas é mais difícil de explicar a um cliente recusado ou a quem toma a decisão. A perda ao voltar para a regressão logística é de cerca de 0,02 de ROC-AUC, ou de 0,01 se a logística receber a interação sócio negativado × idade do CNPJ (relatório 09). Se a Praso precisar justificar cada decisão de crédito, essa troca de desempenho por clareza vale ser avaliada.
- **Poucas variáveis.** Foram usadas 10 variáveis. A busca de hiperparâmetros em validação aninhada quase não mudou a ROC-AUC (relatório 09): o limite parece estar nos dados, e não na configuração dos modelos.

### 2.4. O que pesar além do risco no cadastro

O score diz quem é mais arriscado. Onde ficam os cortes depende de outras quatro coisas:

- **Custo do calote × receita perdida ao recusar.** Os dois erros não custam o mesmo. Aprovar um mau pagador custa o valor em aberto que não volta. Recusar um bom pagador custa a margem dos pedidos que ele faria, hoje e nos próximos meses. Quanto maior a margem da Praso e menor o limite inicial, mais risco vale aceitar. É por isso que o limite inicial pequeno da seção 2.2 importa: ele diminui o custo de aprovar errado sem fechar a porta para quem paga bem.
- **Crescimento da base.** Numa fase em que a Praso quer ganhar clientes, faz sentido aprovar mais cadastros das faixas intermediárias, com limite pequeno, e aceitar um pouco mais de inadimplência no início. Numa fase de proteger o caixa, os cortes sobem. O modelo é o mesmo nos dois casos, e só muda onde a Praso põe os cortes. Por isso este texto não fixa números.
- **Valor esperado do cliente.** Dois cadastros com o mesmo risco podem valer coisas diferentes: um segmento que compra com mais frequência, ou com pedidos maiores, rende mais. O modelo de aplicação mede risco, não valor. Se a Praso quiser usar o valor na decisão, precisa estimá-lo à parte, por exemplo pela média do segmento.
- **Aprender com quem foi aprovado.** O modelo só aprende com clientes que receberam crédito (viés de seleção, na seção 5). Uma sugestão nossa, que não testamos: aprovar com limite mínimo uma pequena parte dos cadastros de risco alto, para medir se eles pagam mesmo pior. Isso custa algum calote, mas mostra se o modelo está recusando bons clientes.

## 3. Clientes recorrentes (modelo comportamental)

### 3.1. O que o modelo comportamental acrescenta

O modelo de aplicação decide o crédito de quem acabou de se cadastrar, só com o que se sabe antes do primeiro pedido (Receita, Serasa, iFood e Google Maps). Depois que o cliente começa a comprar, a Praso passa a ter uma informação de crédito muito valiosa sobre ele: **como ele paga a própria Praso**.

O modelo comportamental soma esse histórico às variáveis de aplicação: número de pedidos, valores e, principalmente, a **intensidade dos atrasos**, que foi o sinal mais forte da exploração (relatório 04).

Na nossa validação, o histórico **não mostrou ganho de ordenação** sobre um bom modelo de aplicação. Nos mesmos 662 recorrentes (2 pedidos ou mais, sem usar o último pedido), o comportamental (0,698) supera uma logística de aplicação treinada só neles (0,658), mas empata com a Random Forest de aplicação treinada em todos os clientes (0,691; p = 0,80). E parte do sinal do histórico vem do número de pedidos, que provavelmente reflete clientes que pararam de comprar depois do calote (relatório 09).

Mesmo assim, para quem já tem histórico, o comportamental deve ser o **score principal**, por dois motivos que não dependem de ordenar melhor:

- **Reage na hora.** Ele é recalculado a cada pedido, então capta os atrasos assim que eles aparecem. O modelo de aplicação só muda se o cadastro ou a Serasa mudarem.
- **Explica a decisão.** É uma regressão logística, que permite dizer ao cliente e à equipe por que o limite mudou (seção 4).

Um modelo empilhado (o score de aplicação mais os agregados de pedidos) chegou a 0,719, o melhor resultado nos recorrentes, mas sem diferença significativa. É a evolução natural, se o ganho se confirmar em mais dados.

### 3.2. Como os dois modelos convivem ao longo da vida do cliente

1. **Cadastro.** O modelo de aplicação decide se o cliente recebe crédito e com qual limite e prazo iniciais. Como ainda não há histórico, esse limite deve ser conservador.
2. **Primeiros pedidos.** Com um pedido só, consideramos que não há histórico suficiente: o nosso modelo comportamental foi treinado com clientes de 2 pedidos ou mais. Esse mínimo é uma escolha nossa, não um limite comprovado de quando o histórico basta, e deve ser validado. Nesse período vale o score de aplicação, junto com regras simples (por exemplo, não liberar um novo pedido com um pagamento atrasado em aberto).
3. **Cliente recorrente.** A partir do histórico mínimo, o score comportamental passa a decidir limite, prazo e bloqueio, pelos motivos da seção 3.1. Como ele já inclui as variáveis de aplicação, não é preciso combinar dois scores: o comportamental usa as mesmas informações do cadastro e acrescenta o histórico.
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

- **Perda esperada, não só probabilidade.** O que importa é o risco vezes a exposição (o limite em aberto). Um cliente de risco médio com limite pequeno pode custar menos do que um de risco baixo com limite muito alto. Para isso, o score precisa ser **calibrado**: a ROC-AUC mede só a ordenação, não se o "10% de chance" é mesmo 10%.
- **Valor do cliente.** Frequência de compra, margem e potencial de crescimento. Bloquear um bom cliente por excesso de cautela também custa: é receita perdida, e ele pode ir para a concorrência.
- **Concentração.** Exposição grande em um mesmo segmento, cidade ou região aumenta o risco de perdas ao mesmo tempo (por exemplo, numa crise local).
- **Explicabilidade.** A regressão logística, o modelo escolhido no comportamental, permite dizer ao cliente e à equipe por que o limite mudou (por exemplo, "os atrasos recentes aumentaram"). Isso facilita a cobrança e a confiança no sistema.
- **Cliente novo, sem histórico.** O custo de recusar um bom cliente que ainda não tem histórico é a receita perdida e a concorrência, e ele nunca vira dado para o modelo. É o argumento para condições intermediárias (limite pequeno, pagamento antecipado) em vez de recusa seca, nas seções 2.2 e 2.4.

## 5. Cuidados para aplicar os modelos

- **Usar só o que já se sabe no momento da decisão.** Em produção, os agregados devem usar apenas pedidos já pagos ou vencidos. O atraso de um pedido que ainda não venceu é desconhecido e não pode entrar como "em dia". É a mesma preocupação com vazamento que nos levou a tirar o último pedido no treino (relatório 05). O número de pedidos merece o mesmo cuidado: no treino, parte do sinal dele parece vir de clientes que pararam de comprar depois do calote (relatório 09), uma informação que não existe no momento da decisão.
- **A ordenação é modesta.** Os dois modelos ordenam melhor que o acaso, mas nenhum chega perto de separar perfeitamente, e nos recorrentes o histórico não mostrou ganho sobre um bom modelo de aplicação. Por isso o score não deve ser o único critério: regras duras e revisão humana continuam valendo para os limites mais altos.
- **Viés de seleção.** O modelo só aprende com clientes que receberam crédito. Quem foi bloqueado não gera histórico, e o modelo nunca descobre se o bloqueio estava certo. Uma pequena parcela de decisões fora da regra (um grupo de controle) ajuda a medir isso.
- **A política muda o comportamento.** Reduzir o limite ou o prazo pode, por si só, alterar como o cliente paga. Por isso a taxa de inadimplência e a ROC-AUC por faixa devem ser acompanhadas mês a mês, e o modelo retreinado quando o desempenho cair.
- **Momento da previsão em aberto.** Treinamos com uma hipótese conservadora sobre o último pedido de cada cliente. Se a Praso confirmar como a inadimplência foi registrada, o modelo deve ser refeito com a definição correta antes de ir para produção.
- **Os números dos dois modelos não são comparáveis diretamente.** A ROC-AUC do modelo de aplicação (0,763) vem dos 3.000 clientes. A do comportamental (0,698) vem só dos 662 clientes com 2 pedidos ou mais, um grupo mais homogêneo e mais difícil de ordenar. Quem lê as duas cifras lado a lado pode concluir, erradamente, que o modelo de aplicação é melhor. Nos mesmos 662, a comparação justa é com a Random Forest de aplicação treinada em todos os clientes (0,691), e as duas empatam (relatório 09).
- **Resultados medidos na própria base.** As variáveis e os modelos foram escolhidos olhando os mesmos dados em que o desempenho foi medido. Antes de usar em produção, vale confirmar em dados novos.

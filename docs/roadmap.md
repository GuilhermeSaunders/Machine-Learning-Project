# Roadmap

**Prazo interno de entrega: 24/11/2026.** Apresentações começam em 26/11/2026.

Entregáveis da cadeira: relatório, slides de apresentação e código no GitHub.

As tarefas detalhadas, com prazos e responsáveis, estão no [board do Jira](https://machine-learing-cin0143.atlassian.net/jira/software/projects/SCRUM/boards/1). Este documento resume o plano.

| # | Etapa | Período | Responsáveis | Saída |
|---|---|---|---|---|
| 0 | Setup do repositório e do ambiente | 03/11 a 05/11 | todos | Ambiente rodando em todas as máquinas, CSVs em `data/raw/` |
| 1 | Estudo dos fundamentos | 03/11 a 14/11 | todos | Comentários "o que aprendi" nas tarefas de estudo do Jira |
| 2 | Exploração e criação de variáveis | 03/11 a 13/11 | todos (um grupo de colunas cada) | Gráficos e achados em `deliverables/findings/`, funções de variáveis em `src/` |
| 3 | Modelo de aplicação | 10/11 a 16/11 | Matheus + Lucas | Comparação de algoritmos e modelo escolhido (ROC-AUC) |
| 4 | Modelo comportamental | 10/11 a 17/11 | Guilherme + Daniel | Agregações de pedidos, comparação de algoritmos e modelo escolhido |
| 5 | Política de crédito (texto) | 17/11 a 20/11 | cada dupla escreve a parte do seu modelo | Discussão escrita em `deliverables/report/` |
| 6 | Relatório e slides finais | 21/11 a 24/11 | todos | `deliverables/report/` e `deliverables/slides/` fechados |
| 7 | Ensaio da apresentação | 25/11 | todos | — |
| 8 | Apresentações | a partir de 26/11 | todos | — |

## Como trabalhamos

- **Duplas fixas:** Guilherme + Daniel e Matheus + Lucas. A revisão de Pull Requests acontece dentro da dupla.
- **Tarefas pequenas, com dono:** cada tarefa cabe em poucas horas e tem um dono, que garante que ela ande. Se o dono travar, devolve a tarefa no board e outra pessoa pega.
- **Conversa curta toda segunda** (09/11, 16/11, 23/11): ver o que andou, redistribuir e detalhar as tarefas da semana seguinte.
- **Estudo junto da tarefa:** cada conceito é estudado logo antes da etapa que precisa dele (ex.: ROC-AUC antes de avaliar o primeiro modelo). Ao terminar uma tarefa de estudo, cada pessoa comenta no Jira, em 3 frases, o que aprendeu e onde isso aparece no projeto.

## Divisão da exploração (etapa 2)

| Grupo de colunas | Responsável |
|---|---|
| Carregamento dos dados e taxa geral de inadimplência (base para os outros, até 05/11) | Guilherme |
| Pedidos: `valor`, `atraso`, `data_entrega` | Guilherme |
| Definição do "momento da previsão" do modelo comportamental | Guilherme |
| Cadastro/Receita: `uf`, `municipio`, `segmento_cliente`, `natureza_juridica`, `fonte_cliente`, `cnae_codigo`, `capital_social`, `idade_cnpj` | Daniel |
| Serasa: `serasa_*` | Matheus |
| iFood e Google Maps: `ifood_*`, `google_maps_*` | Lucas |

## Política de crédito (etapa 5)

- **Matheus + Lucas:** aprovação de clientes novos (modelo de aplicação) e o que considerar além do risco.
- **Guilherme + Daniel:** componente comportamental (limite, prazo e bloqueio de clientes recorrentes).
- **20/11:** as duplas trocam os textos, revisam a parte da outra e juntam tudo em uma seção única.

> As datas foram ajustadas em 03/11 porque o setup e a exploração inicial ainda não tinham começado. Mudanças de datas ou responsáveis devem ser refletidas aqui e no Jira.
>
> **Ajuste de 12/11:** o carregamento dos dados (SCRUM-23), a exploração dos pedidos (SCRUM-24) e a definição do momento da previsão (SCRUM-25) atrasaram, e o modelo comportamental depende deles. Para não comprometer a qualidade, só andou o que está na cadeia dessas tarefas: a exploração (etapa 2) fecha em 13/11; a base de treino do comportamental (SCRUM-31) vai para 14/11, o baseline (SCRUM-32) para 16/11 e a comparação de algoritmos (SCRUM-33) para 17/11, e a etapa 4 fecha em 17/11. A política de crédito (etapa 5), o relatório e os slides (etapa 6) e as apresentações mantêm as datas.

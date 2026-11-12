# Como manipular os dados

Os CSVs da Praso estão sob o *Termo de Confidencialidade e Uso Responsável de Dados* (Praso × CIn-UFPE), que cada membro assinou. Esta regra vale para todo o time: **os dois arquivos originais nunca são alterados; todo trabalho acontece em cópias.**

## O que o termo exige

| # | Cláusula | O que isso significa para nós |
|---|---|---|
| 1 | Uso exclusivamente acadêmico | Só para a disciplina. Nada de portfólio, estudo pessoal ou outro projeto. |
| 2 | Não compartilhar os dados **nem qualquer subconjunto** com terceiros que não participem da disciplina, em qualquer formato ou meio | Linhas de clientes, amostras e arquivos derivados não saem do time e do professor. **Isso inclui ferramentas de IA**: colar ou deixar uma IA ler linhas dos CSVs é transmiti-las a um terceiro. |
| 3 | Não armazenar em repositórios públicos (GitHub, Google Drive aberto etc.) e **não usar os dados após o fim da disciplina** | O repositório nunca é público com dados. **Ao fim da disciplina, cada pessoa apaga `data/` do computador.** |
| 4 | Comunicar imediatamente qualquer incidente à Praso, **antes de qualquer outra ação** | Ver "Se algo vazar" abaixo. |
| 5 | Não tentar reverter a anonimização | Não cruzar com fontes externas para identificar clientes (por exemplo, descobrir qual padaria é o "Segmento 7"). |

O descumprimento pode ter consequências acadêmicas e legais (LGPD).

## Se algo vazar

Um arquivo de dados foi commitado ou enviado, uma IA recebeu linhas de clientes, um computador foi perdido: **avise primeiro a equipe da Praso**, pelo contato que o professor forneceu, e só depois tente corrigir (apagar do histórico, trocar de branch etc.). Avise também o resto do time. Não tente resolver sozinho em silêncio.

## Estrutura de `data/`

```
data/
  raw/          os 2 originais da Praso. Intocáveis.
  processed/    cópias derivadas e geradas por código (limpas, com variáveis novas, agregadas)
  sandbox/      cópias livres de cada pessoa para testar ideias (sandbox/<name>/)
```

Tudo dentro de `data/` é ignorado pelo Git (só as pastas são versionadas, via `.gitkeep`). **Nada disso vai para o repositório**, nem os arquivos derivados: um arquivo gerado a partir de dado confidencial continua sendo confidencial.

## Os originais (`data/raw/`)

Os nomes abaixo são os propostos. Quem baixou os arquivos com nomes em português (`clientes.csv`, `pedidos.csv`) não precisa renomear: o carregamento em `credit_risk.data` (`load_customers`, `load_orders`) aceita os dois. Leia os dados sempre por essas funções, em vez de repetir `pd.read_csv` em cada notebook.

| Arquivo | Conteúdo |
|---|---|
| `data/raw/customers.csv` | Tabela de clientes (ver [02-data.md](specification/02-data.md)) |
| `data/raw/orders.csv` | Tabela de pedidos (ver [02-data.md](specification/02-data.md)) |

Regras:

1. **Nunca edite, renomeie colunas, nem salve por cima.** No código, só leia desses arquivos (`pd.read_csv("data/raw/customers.csv")`). Nenhum `to_csv` pode apontar para `data/raw/`.
2. **Trave os originais contra escrita**, para evitar acidentes:
   - Windows (PowerShell): `attrib +R data\raw\*.csv`
   - macOS/Linux: `chmod a-w data/raw/*.csv`
3. **Todos devem ter exatamente o mesmo arquivo.** Depois de baixar, calcule o hash e compare com o da tabela abaixo:
   - Windows (PowerShell): `Get-FileHash data\raw\customers.csv`
   - macOS/Linux: `shasum -a 256 data/raw/customers.csv`

   | Arquivo | SHA-256 |
   |---|---|
   | `customers.csv` | `252423906c7ef1f8b5de13ed9677f176fd28b190a4382988f99397d722709587` |
   | `orders.csv` | `123ef09483dbbcdecdbe64618df5839151917627f6e9e7ad11df6d6399bd623a` |

   Se o hash for diferente, não prossiga: o resultado de vocês não será comparável.
4. Se um original for corrompido ou apagado, baixe de novo da fonte original, confira o hash e retrave o arquivo.

## As cópias de trabalho

Podem ser alteradas à vontade, sempre a partir do original:

- **`data/processed/`:** arquivos que o time inteiro usa (ex.: `customers_features.csv`, `orders_aggregated.csv`). Gere-os **por código** (um notebook ou uma função em `src/credit_risk/`) que lê `data/raw/` e escreve em `data/processed/`. Assim qualquer pessoa os recria em minutos e ninguém depende do arquivo de outra pessoa.
- **`data/sandbox/<your-name>/`:** cópias suas para experimentos rápidos. Não são compartilhadas e podem ser apagadas a qualquer momento.

Boas práticas:

- **Reprodutibilidade:** se você não consegue apagar a cópia e recriá-la rodando o código, o código está incompleto.
- **Nomes que dizem o que contêm:** `customers_features.csv`, não `clientes_v2_final.csv`.
- **Uma transformação, um lugar:** quando uma limpeza ou variável nova se estabilizar, ela vai para `src/credit_risk/` e deixa de ser repetida em cada notebook.
- **Cuidado com o que sai da pasta `data/`:** gráficos agregados podem ir para `deliverables/`, mas não imprima nem exporte linhas individuais de clientes em notebooks, relatório ou slides.
- **Ferramentas de IA:** não cole linhas dos CSVs (`df.head()`, `df.sample()`, mensagens de erro com valores) em chats nem deixe agentes lerem os arquivos. Descrever o esquema (nomes e tipos das colunas, que já estão na especificação) é seguro. Estatísticas agregadas (contagens, taxas, ROC-AUC) são uma zona cinza: o termo fala em "qualquer subconjunto" dos dados e não esclarece o caso, então confirmem com o professor antes de colá-las em ferramentas de IA.

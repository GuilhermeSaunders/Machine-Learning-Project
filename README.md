# Previsão de Inadimplência — Projeto de Aprendizado de Máquina

Projeto da cadeira de Aprendizado de Máquina, desenvolvido em parceria com a **Praso**, uma startup que oferece prazo de pagamento a pequenos varejistas. O objetivo é prever a probabilidade de um cliente ficar inadimplente, de modo que o score ordene bem os clientes (métrica: **ROC-AUC**).

Serão construídos dois modelos, cada um escolhido após comparar vários algoritmos:

- **Modelo de aplicação:** avalia clientes novos, usando só dados disponíveis antes do cadastro.
- **Modelo comportamental:** avalia clientes recorrentes, somando o histórico de pedidos.

Além disso, o projeto inclui uma discussão escrita sobre como aplicar os modelos em uma política de crédito.

**Entregas:** relatório, slides de apresentação e código neste repositório. **Prazo interno: 24/11/2026**; apresentações a partir de 26/11/2026.

## Equipe

Guilherme Saunders, Daniel, Matheus e Lucas. Todos passam por todas as etapas (exploração, modelagem e política de crédito); o objetivo é aprender.

## Documentação

| Documento | Conteúdo |
|---|---|
| [docs/specification/01-context.md](docs/specification/01-context.md) | Ciclo de caixa, Praso, score de crédito e ROC-AUC |
| [docs/specification/02-data.md](docs/specification/02-data.md) | Dicionário de colunas (clientes e pedidos) |
| [docs/specification/03-challenge.md](docs/specification/03-challenge.md) | Exploração, os dois modelos e a parte de aplicação |
| [docs/specification/04-suggestions.md](docs/specification/04-suggestions.md) | Sugestões de variáveis e cuidados |
| [docs/roadmap.md](docs/roadmap.md) | Etapas, responsáveis e datas |
| [docs/data-handling.md](docs/data-handling.md) | Como manipular os dados: originais intocáveis e cópias de trabalho |
| [deliverables/findings/TEMPLATE.md](deliverables/findings/TEMPLATE.md) | Template de relatório para cada experimento ou análise |
| [AGENTS.md](AGENTS.md) | Instruções para ferramentas de IA (o `CLAUDE.md` aponta para ele) |

## Organização do projeto

```
README.md
pyproject.toml / uv.lock     dependências e ambiente (uv)
docs/
  specification/             especificação da Praso dividida por assunto
  roadmap.md                 etapas e prazos
data/                        dados (fora do Git); ver docs/data-handling.md
  raw/                       os 2 CSVs originais da Praso, nunca alterados
  processed/                 cópias de trabalho geradas por código
  sandbox/<name>/            cópias livres de cada pessoa
notebooks/                   exploração e experimentos (Jupyter)
  sandbox/<name>/            experimentos individuais
src/credit_risk/             código reaproveitável (limpeza, features, modelos)
tests/                       testes (pytest) do código em src/
deliverables/
  findings/                  relatórios de experimento (TEMPLATE.md), gráficos e tabelas
  report/                    relatório
  slides/                    apresentação
```

### Como as partes se conectam

```
data/  ──►  notebooks/  ──►  src/credit_risk/  ──►  deliverables/
(CSVs)      (explorar,       (código que se         (achados, relatório
            testar ideias)   estabilizou)           e slides)
```

1. Os CSVs originais ficam em `data/raw/` e **nunca** são alterados; o trabalho é feito em cópias (`data/processed/`, `data/sandbox/`). Nada de `data/` vai para o Git.
2. Exploração e experimentos acontecem em `notebooks/`. Notebooks consolidados são numerados (`01-exploration.ipynb`, `02-application-model.ipynb` etc.); experimentos soltos ficam em `notebooks/sandbox/<your-name>/`.
3. Quando um trecho se estabiliza (limpeza de dados, criação de variáveis, treino e avaliação), ele vai para `src/credit_risk/` como módulo `.py` e é importado pelos notebooks (`from credit_risk import ...`). Assim os dois modelos reaproveitam o mesmo código.
4. Gráficos, tabelas e conclusões que vão para o relatório e para os slides são reunidos em `deliverables/`.

## Setup

Pré-requisito: [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/GuilhermeSaunders/Machine-Learning-Project.git
cd Machine-Learning-Project
uv sync                          # cria o .venv com Python 3.12 e instala as dependências
uv run nbstripout --install      # uma vez por clone: limpa as saídas dos notebooks no commit
uv run jupyter lab               # abre o Jupyter
```

### Qualidade do código

```bash
uv run ruff check .      # aponta erros e imports fora de ordem
uv run ruff format .     # formata o código
uv run pytest            # roda os testes em tests/
```

Rode os três antes de abrir um Pull Request. O `pytest` inclui testes que garantem que os CSVs e demais arquivos de dados continuam ignorados pelo Git e que nenhum deles foi versionado; se falharem, **não faça o commit**. Testes das funções de `src/credit_risk/` entram junto com elas.

O CI (GitHub Actions, em [.github/workflows/ci.yml](.github/workflows/ci.yml)) roda as mesmas verificações em todo Pull Request para a `main`, e também confere se algum notebook foi versionado com saídas. Um PR só deve ser mesclado com o CI verde.

### Dados

Os CSVs da Praso estão sob o **Termo de Confidencialidade Praso × CIn-UFPE**, que também proíbe usá-los após o fim da disciplina e transmitir qualquer parte deles a terceiros (inclusive ferramentas de IA). Resumo e procedimento em caso de incidente em [docs/data-handling.md](docs/data-handling.md). Baixe-os diretamente da fonte e coloque os dois originais em `data/raw/`. A pasta `data/` é ignorada pelo Git, assim como qualquer `.csv`, `.parquet` e `.xlsx`. **Não force a adição desses arquivos ao Git** (`git add -f`): o que entra no histórico não sai de verdade, e o repositório será compartilhado para a entrega.

**Os dois originais nunca são alterados**: todo o trabalho é feito em cópias. Leia o guia completo em [docs/data-handling.md](docs/data-handling.md) antes de mexer nos dados.

Cuidado também com notebooks: o `nbstripout` remove as saídas no commit, mas não revise apenas confiando nele. Não imprima tabelas com linhas de clientes em células que vão para o Git.

## Como trabalhamos

- Cada pessoa trabalha em um branch (`name/topic`) e abre um Pull Request para a `main`.
- Outra pessoa da equipe revisa antes do merge.
- Nomes de pastas e arquivos em inglês; documentação e textos em português.
- Cada experimento ou análise relevante vira um relatório em `deliverables/findings/`, copiado de [TEMPLATE.md](deliverables/findings/TEMPLATE.md) e numerado (`03-baseline-logistic-application.md`).
- Ferramentas de IA seguem o [AGENTS.md](AGENTS.md). Atenção: **não exponha linhas dos CSVs a elas**; isso é transmitir os dados a um terceiro, o que o termo de confidencialidade proíbe.

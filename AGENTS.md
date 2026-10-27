# AGENTS.md

Instruções para ferramentas de IA (Claude Code, Copilot, Cursor etc.) trabalhando neste repositório. Pessoas devem ler o [README](README.md).

## Projeto

Projeto de Aprendizado de Máquina em parceria com a Praso: prever a probabilidade de inadimplência de pequenos varejistas. Dois modelos, cada um escolhido após comparar vários algoritmos:

- **Aplicação:** cliente novo, usando só dados disponíveis **antes** do cadastro.
- **Comportamental:** cliente ativo, somando agregados do histórico de pedidos.

Métrica: **ROC-AUC** (o que importa é ordenar bem os clientes). Também há uma discussão escrita sobre política de crédito. Prazo interno: 24/11/2026. A especificação completa está em `docs/especificacao/` (dicionário de colunas em `02-dados.md`); etapas em `docs/roadmap.md`.

Os usuários são estudantes e o objetivo é **aprender**: explique o raciocínio por trás das escolhas (por que essa métrica, esse split, essa variável) em vez de entregar código opaco. Prefira soluções simples e legíveis a soluções sofisticadas.

## Dados confidenciais (regra mais importante)

Os CSVs da Praso estão sob o Termo de Confidencialidade Praso × CIn-UFPE, que proíbe transmitir os dados **ou qualquer subconjunto** a terceiros fora da disciplina. Uma ferramenta de IA que lê linhas dos CSVs as transmite ao provedor, então isso é uma violação. Resumo do termo em `docs/data-handling.md`.

- **Nunca** leia, imprima, cole em conversa nem resuma linhas de clientes (nem amostras, nem `head()`/`sample()`, nem valores em mensagens de erro). Para inspecionar os dados, use apenas esquema (colunas, tipos). Estatísticas agregadas (contagens, taxas) são uma zona cinza não esclarecida pelo termo: prefira escrever o código e deixar o usuário rodá-lo e interpretar o resultado, sem que a saída volte para você.
- Não tente identificar clientes nem cruzar os dados com fontes externas (cláusula de anonimização).
- Se houver suspeita de vazamento (dados commitados, linhas expostas), **pare e avise o usuário** que a Praso precisa ser notificada imediatamente, antes de qualquer correção.
- Os originais ficam em `data/raw/` e **nunca** são alterados nem sobrescritos. Derivados vão para `data/processed/`, gerados por código. Veja `docs/data-handling.md`.
- Nada de `data/` vai para o Git. Nunca use `git add -f` nem altere o `.gitignore` para afrouxar a proteção. Se `tests/test_data_protection.py` falhar, pare e avise.
- Em notebooks, não deixe saídas com linhas de clientes (`df.head()` mostra dados reais). Em relatórios e slides, use apenas agregados.

## Comandos

```bash
uv sync                      # instala o ambiente (Python 3.12)
uv run jupyter lab           # notebooks
uv run ruff check .          # lint
uv run ruff format .         # formatação
uv run pytest                # testes
```

Use sempre `uv run ...`; não instale pacotes com `pip`. Dependência nova: `uv add <pacote>` (ou `uv add --dev`) e avise o time.

## Estrutura

- `notebooks/`: exploração e experimentos; numerados (`01-exploration.ipynb`), experimentos soltos em `notebooks/sandbox/<nome>/`.
- `src/credit_risk/`: código estável e reaproveitável (limpeza, variáveis, treino, avaliação). Tem testes em `tests/`.
- `deliverables/findings/`: relatórios de experimento (use `TEMPLATE.md`), gráficos e tabelas. `deliverables/report/` e `deliverables/slides/`: entregas finais.
- `data/`: fora do Git (ver acima).

Quando um trecho de notebook se estabilizar, mova-o para `src/credit_risk/` com um teste e importe-o no notebook (`from credit_risk import ...`).

## Convenções

- Nomes de pastas, arquivos e identificadores em **inglês**; documentação, comentários e relatórios em **português**. Os nomes das colunas dos dados ficam como estão (ex.: `idade_cnpj`).
- Mantenha o estilo do código vizinho. O `ruff` é a referência (linha de 100 caracteres).
- Notebooks: não edite o JSON do `.ipynb` à mão. As saídas são removidas no commit pelo `nbstripout`.
- Siga o fluxo: branch `nome/assunto`, Pull Request para a `main`, revisão de outra pessoa. Não faça commit nem push sem o usuário pedir, e nunca direto na `main`.

## Modelagem: o que evita erros comuns

- **Comece pelo baseline** (regressão logística) e compare outros algoritmos (ex.: XGBoost) por ROC-AUC. Nem sempre o mais complexo vence.
- **Vazamento de dados (leakage):** o modelo de aplicação só pode usar variáveis conhecidas antes do cadastro. Ajuste imputações, codificações e escalas **apenas no treino** (use `Pipeline`), nunca no conjunto inteiro. No modelo comportamental, agregue apenas pedidos anteriores ao momento da previsão; se a definição temporal não estiver clara, pergunte antes de assumir.
- **Validação:** validação cruzada estratificada (as classes são desbalanceadas), `random_state` fixo, e reporte média e desvio entre folds, não um número isolado.
- **Overfitting:** cuidado com categóricas de baixa frequência (ex.: municípios com poucos clientes); agrupe categorias raras.
- **Intervalos:** `idade_cnpj` e outras variáveis vêm em intervalos como `(150-250]`; converta para o ponto médio antes de usar.
- **Nulos têm significado:** `ifood_*` e `google_maps_*` nulos indicam que o cliente não está na plataforma; crie indicadores de presença em vez de apenas imputar.
- Cada experimento relevante vira um relatório em `deliverables/findings/`, a partir de `TEMPLATE.md`.

## Antes de dizer que terminou

Rode `uv run ruff check .`, `uv run ruff format --check .` e `uv run pytest`, e informe o resultado. Se algo não pôde ser verificado (por exemplo, por falta dos CSVs na máquina), diga isso explicitamente.

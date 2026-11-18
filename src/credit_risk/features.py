"""Variáveis derivadas das colunas de cadastro (Receita Federal)."""

import math
import numbers
import re
import unicodedata

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

# Um intervalo como "(150, 250]": abre com ( ou [, dois números separados por vírgula
# e fecha com ) ou ]. Os números podem ser negativos, decimais ou "inf".
_COMMA_INTERVAL = re.compile(r"^[\(\[]\s*(\S+?)\s*,\s*(\S+?)\s*[\)\]]$")

# O formato citado na documentação, "(150-250]", usa hífen como separador.
# Só aceitamos números positivos aqui, para o hífen não ser confundido com o sinal de menos.
_DASH_INTERVAL = re.compile(r"^[\(\[]\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?|inf)\s*[\)\]]$")


def _parse_interval(label: object) -> tuple[float, float] | None:
    """Devolve (início, fim) de um rótulo de intervalo, ou None se não for um intervalo."""
    if not isinstance(label, str):
        return None
    text = label.strip()
    match = _COMMA_INTERVAL.match(text) or _DASH_INTERVAL.match(text)
    if match is None:
        return None
    try:
        return float(match.group(1)), float(match.group(2))
    except ValueError:
        return None


def _midpoint(label: object) -> float:
    bounds = _parse_interval(label)
    if bounds is None:
        return math.nan
    low, high = bounds
    low_open, high_open = math.isinf(low), math.isinf(high)
    if low_open and high_open:
        return math.nan
    # Faixa aberta (ex.: "(2400, inf]") não tem ponto médio. Usamos o limite conhecido:
    # ele fica acima do ponto médio da faixa anterior, então a ordem entre as faixas se mantém.
    if high_open:
        return low
    if low_open:
        return high
    return (low + high) / 2


def interval_midpoint(values: pd.Series) -> pd.Series:
    """Converte rótulos de intervalo, como "(150, 250]", no ponto médio de cada faixa.

    Valores ausentes ou que não são intervalos viram NaN. Conte os NaN depois de aplicar:
    se aparecerem mais do que os nulos originais, há algum formato que o código não reconhece.
    """
    # Calcula uma vez por rótulo distinto (são poucas faixas) e repete para cada linha.
    lookup = {label: _midpoint(label) for label in values.dropna().unique()}
    return values.map(lookup).astype("float64")


# --- CNAE -------------------------------------------------------------------------------------

# Nomes das colunas novas, do nível mais geral para o mais específico.
CNAE_LEVELS = ["cnae_divisao", "cnae_grupo", "cnae_classe", "cnae_subclasse"]

_NO_CNAE = (None, None, None, None)


def _cnae_digits(code: object) -> str | None:
    """Reduz um código CNAE aos seus 7 dígitos, ou devolve None se não for um CNAE."""
    # Se o CSV for lido como número, o pandas entrega int ou float (5611201 ou 5611201.0).
    if isinstance(code, numbers.Real) and not isinstance(code, bool):
        if math.isnan(code) or math.isinf(code) or float(code) != int(code):
            return None
        code = str(int(code))
    if not isinstance(code, str):
        return None
    digits = re.sub(r"\D", "", code)  # tira pontos, hífens e barras
    # Lido como número, "01.11-3-01" vira 111301 e perde o zero da frente. Devolvemos o zero,
    # mas só quando o texto veio sem pontuação: "56.11-2-0" não perdeu zero, está truncado.
    bare_number = code.strip().isdigit()
    if len(digits) == 6 and bare_number:
        digits = "0" + digits
    return digits if len(digits) == 7 else None


def _split_cnae_code(code: object) -> tuple:
    digits = _cnae_digits(code)
    if digits is None:
        return _NO_CNAE
    division = digits[:2]
    group = f"{division}.{digits[2:4]}"
    class_ = f"{group}-{digits[4]}"
    subclass = f"{class_}-{digits[5:]}"
    return division, group, class_, subclass


def split_cnae(values: pd.Series) -> pd.DataFrame:
    """Quebra o código CNAE em divisão, grupo, classe e subclasse, como a Praso define.

    Exemplo da especificação (docs/specification/04-suggestions.md): "56.11-2-04" vira
    divisão "56", grupo "56.11", classe "56.11-2" e subclasse "56.11-2-04".

    No IBGE o grupo tem 3 dígitos ("56.1"), e o dígito depois do hífen da classe é um
    verificador calculado a partir dos 4 primeiros; lá, o grupo da Praso e a classe seriam
    redundantes. Nos dados anonimizados não são: o notebook de conferência do CNAE
    (notebooks/sandbox/daniel/02-cnae-split-check.ipynb) encontrou grupos com mais de uma
    classe. Por isso os quatro níveis são mantidos.

    Devolve uma tabela com as colunas de `CNAE_LEVELS`, uma linha por valor de entrada e o
    mesmo índice. Códigos ausentes ou em formato desconhecido ficam vazios nos quatro níveis.
    """
    parts = {code: _split_cnae_code(code) for code in values.dropna().unique()}
    rows = [parts.get(code, _NO_CNAE) if pd.notna(code) else _NO_CNAE for code in values]
    return pd.DataFrame(rows, columns=CNAE_LEVELS, index=values.index)


# --- Categorias raras -------------------------------------------------------------------------


class RareCategoryGrouper(TransformerMixin, BaseEstimator):
    """Junta as categorias com poucos clientes numa categoria só ("outros").

    Uma categoria com 2 clientes e 2 calotes mostra 100% de inadimplência por acaso; o modelo
    aprenderia esse ruído (overfitting). Juntar as raras evita isso.

    Funciona como os transformadores do scikit-learn, em duas etapas:

    - `fit(X)`: conta os clientes de cada categoria **só nos dados de treino** e guarda as
      que têm pelo menos `min_count` clientes. Contar no conjunto inteiro deixaria
      informação do teste vazar para o treino.
    - `transform(X)`: troca por `other_label` toda categoria que não foi guardada, inclusive
      as que nunca apareceram no treino. Valores ausentes continuam ausentes.

    Recebe uma tabela (DataFrame) e trata cada coluna separadamente.
    """

    def __init__(self, min_count: int = 30, other_label: str = "outros"):
        self.min_count = min_count
        self.other_label = other_label

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = list(X.columns)
        self.frequent_categories_ = {}
        for column in X.columns:
            counts = X[column].value_counts()  # ignora ausentes
            self.frequent_categories_[column] = set(counts[counts >= self.min_count].index)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "frequent_categories_")
        X = pd.DataFrame(X).copy()  # copia para não alterar a tabela original
        for column, frequent in self.frequent_categories_.items():
            keep = X[column].isin(frequent) | X[column].isna()
            # astype("object"): numa coluna category, "outros" não é uma categoria válida.
            X[column] = X[column].astype("object").where(keep, self.other_label)
        return X

    def get_feature_names_out(self, input_features=None):
        return list(self.feature_names_in_)


# --- Capital x interior -----------------------------------------------------------------------

# Capital de cada estado (fonte: IBGE). Nomes já padronizados: maiúsculas e sem acento.
STATE_CAPITALS = {
    "AC": "RIO BRANCO",
    "AL": "MACEIO",
    "AM": "MANAUS",
    "AP": "MACAPA",
    "BA": "SALVADOR",
    "CE": "FORTALEZA",
    "DF": "BRASILIA",
    "ES": "VITORIA",
    "GO": "GOIANIA",
    "MA": "SAO LUIS",
    "MG": "BELO HORIZONTE",
    "MS": "CAMPO GRANDE",
    "MT": "CUIABA",
    "PA": "BELEM",
    "PB": "JOAO PESSOA",
    "PE": "RECIFE",
    "PI": "TERESINA",
    "PR": "CURITIBA",
    "RJ": "RIO DE JANEIRO",
    "RN": "NATAL",
    "RO": "PORTO VELHO",
    "RR": "BOA VISTA",
    "RS": "PORTO ALEGRE",
    "SC": "FLORIANOPOLIS",
    "SE": "ARACAJU",
    "SP": "SAO PAULO",
    "TO": "PALMAS",
}


def normalize_name(name: object) -> str | None:
    """Padroniza um nome de lugar: maiúsculas, sem acento e sem espaços repetidos.

    Assim "São Luís", "SAO LUIS" e " sao  luis " viram o mesmo texto.
    """
    if not isinstance(name, str):
        return None
    without_accents = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(without_accents.upper().split()) or None


def is_state_capital(uf: pd.Series, municipio: pd.Series) -> pd.Series:
    """Diz se o município do cliente é a capital do seu estado (True) ou não (False).

    Fica vazio (NA) quando falta a UF ou o município, ou quando a UF não é uma sigla
    conhecida. Atenção: um nome de capital escrito de outro jeito nos dados (abreviado, com
    a UF junto etc.) vira False sem aviso; confira no notebook antes de usar.
    """
    capital = uf.map(lambda value: STATE_CAPITALS.get(normalize_name(value)))
    city = municipio.map(normalize_name)
    result = pd.Series(capital == city, index=uf.index, dtype="boolean")
    return result.mask(capital.isna() | city.isna())

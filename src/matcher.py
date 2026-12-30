"""Similaridade textual por TF-IDF e cosseno (F4.2).

A métrica compara o título/contexto da vaga com o cargo/resumo do currículo
e retorna sempre um valor em ``[0.0, 1.0]``.

Este módulo também implementa a pontuação ponderada de stack tecnológico
(F4.3): :func:`compute_tech_score` e :func:`extract_technologies`, e o
pré-processamento bilíngue com extração de palavras-chave (F4.1):
:func:`extract_keyword_matches` (em ``src/stopwords.py`` estão as listas
locais de stopwords PT/EN, sem downloads em runtime).
"""

from __future__ import annotations

import math
import numbers
import re
import string
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:  # import como pacote
    from .cargo_match import evaluate_cargo
    from .match_metadata import (
        CandidateProfile,
        JobMeta,
        level_score,
        location_score,
        modality_score,
        parse_salary_amount,
    )
    from .stopwords import get_stopwords
except ImportError:  # import direto (os testes inserem src/ no sys.path)
    from cargo_match import evaluate_cargo
    from match_metadata import (
        CandidateProfile,
        JobMeta,
        level_score,
        location_score,
        modality_score,
        parse_salary_amount,
    )
    from stopwords import get_stopwords

__all__ = [
    # F4.4 — régua multi-critério e score final (0 a 100)
    "CRITERIA_ORDER",
    "DEFAULT_TECH_WEIGHT",
    "MAX_TECH_WEIGHT",
    "MIN_TECH_WEIGHT",
    "NEUTRAL_TECH_SCORE",
    "SENIORITY_LEVELS",
    "CriterionScore",
    "KeywordMatch",
    "MatchResult",
    "TechMatch",
    "TechScoreBreakdown",
    "WeightedAggregate",
    "aggregate_weighted_breakdown",
    "aggregate_weighted_score",
    "compute_match_score",
    "compute_tech_score",
    "compute_tfidf_cosine",
    "extract_keyword_matches",
    "extract_technologies",
    "normalize_tech_name",
    "seniority_score",
]


def _as_text(value: str | None) -> str:
    """Converte a entrada para texto, tratando ``None`` e tipos não-string."""
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _clean_stopwords(stopwords: set[str] | None) -> list[str]:
    """Normaliza o conjunto de stopwords (remove vazios e minúsculas)."""
    cleaned = set()
    for word in stopwords or ():
        word = _as_text(word).strip().lower()
        if word:
            cleaned.add(word)
    return sorted(cleaned)


def compute_tfidf_cosine(text_a: str, text_b: str, stopwords: set[str]) -> float:
    """Calcula a similaridade de cosseno TF-IDF entre dois textos.

    Vetoriza os textos com ``TfidfVectorizer`` usando unigramas e bigramas
    (``ngram_range=(1, 2)``) e aplica ``cosine_similarity`` do scikit-learn.

    Args:
        text_a: Texto da vaga (título/contexto).
        text_b: Texto do currículo (cargo/resumo).
        stopwords: Conjunto de palavras a ignorar. A lista é normalizada
            (minúsculas e sem espaços) antes de ser aplicada ao vetorizador.

    Returns:
        Float em ``[0.0, 1.0]``. Retorna ``0.0`` quando algum texto é vazio,
        quando o vocabulário resultante é vazio (ex.: só stopwords) ou quando
        o cálculo não é possível — nunca lança ``ValueError: empty vocabulary``.
    """
    a = _as_text(text_a).strip()
    b = _as_text(text_b).strip()
    if not a or not b:
        return 0.0

    stop_words = _clean_stopwords(stopwords)
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words=stop_words or None)
        matrix = vectorizer.fit_transform([a, b])
    except ValueError:
        # Vocabulário vazio (texto só com stopwords ou sem tokens utilizáveis).
        return 0.0

    score = float(cosine_similarity(matrix)[0, 1])
    if math.isnan(score):  # NaN de segurança (ex.: vetor nulo inesperado)
        return 0.0
    return min(1.0, max(0.0, score))


# ---------------------------------------------------------------------------
# F4.3 — Pontuação ponderada de stack tecnológico (0 a 5)
# ---------------------------------------------------------------------------
#
# s_tech = sum(p_k for k in (vaga ∩ cv) if p_k > 0)
#          / sum(p_k for k in vaga if p_k > 0)
#
# Peso 0 remove a tecnologia dos dois lados da fração. Se o denominador
# efetivo for 0, o fallback neutro exato é 0.5 (nunca divisão por zero).

#: Faixa válida de pesos individuais de tecnologia (US-4.3).
MIN_TECH_WEIGHT = 0
MAX_TECH_WEIGHT = 5

#: Peso usado para tecnologias da vaga ausentes do mapa de pesos.
DEFAULT_TECH_WEIGHT = 1

#: Fallback neutro quando não há denominador efetivo (spec F4.3).
NEUTRAL_TECH_SCORE = 0.5

#: Caracteres que contam como "palavra" nas fronteiras de regex. Inclui
#: dígitos e underline para evitar casamentos parciais em identificadores.
_WORD_CHAR = r"[0-9A-Za-z_]"


def normalize_tech_name(name: str) -> str:
    """Normaliza um nome de tecnologia para comparação.

    Aplica NFKC (compatibilidade Unicode), ``casefold`` (mais forte que
    ``lower()``) e remove espaços nas pontas. Não remove acentos: nomes
    como ``Node.js`` e ``C#`` precisam ser preservados fielmente.

    Args:
        name: nome textual da tecnologia.

    Returns:
        Chave de comparação case-insensitive.

    Raises:
        TypeError: se ``name`` não for uma string.
    """
    if not isinstance(name, str):
        raise TypeError(
            f"nome de tecnologia deve ser texto; recebido {type(name).__name__}."
        )
    return unicodedata.normalize("NFKC", name).casefold().strip()


class TechMatch(NamedTuple):
    """Tecnologia da vaga e seu peso na régua.

    É um ``NamedTuple``: comparável/iterável como tupla ``(tecnologia,
    peso)`` e também acessível por atributo (``.tech``/``.weight``), o que
    facilita asserções em testes e consumo em relatórios.
    """

    tech: str
    weight: int


@dataclass
class TechScoreBreakdown:
    """Detalhamento do ``s_tech``.

    Attributes:
        s_tech: nota ponderada em ``[0.0, 1.0]``; exatamente ``0.5`` quando
            o denominador efetivo é zero (fallback neutro).
        found: tecnologias da vaga com peso ``> 0`` presentes no CV, na
            ordem em que aparecem em ``job_techs`` (sem duplicatas).
        missing: tecnologias da vaga com peso ``> 0`` ausentes no CV,
            ordenadas do maior peso para o menor (ordem estável em empates).
        excluded: tecnologias da vaga com peso ``0``, removidas dos dois
            lados da conta (numerador e denominador).
        neutral: ``True`` quando o fallback neutro ``0.5`` foi usado.
    """

    s_tech: float
    found: list[TechMatch]
    missing: list[TechMatch]
    excluded: list[TechMatch] = field(default_factory=list)
    neutral: bool = False

    @property
    def score(self) -> float:
        """Alias de :attr:`s_tech` para consumidores que preferem ``score``."""
        return self.s_tech


def _coerce_weight(value: Any, context: str) -> int:
    """Converte e valida um peso de tecnologia (inteiro em 0..5).

    Aceita ``int`` e ``float`` integral (ex.: ``3.0``); rejeita booleanos,
    floats não inteiros, números não finitos e valores fora da faixa.
    """
    if isinstance(value, bool):
        raise TypeError(f"{context}: peso booleano não é permitido ({value!r}).")
    if isinstance(value, numbers.Integral):
        weight = int(value)
    elif isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number) or not number.is_integer():
            raise ValueError(
                f"{context}: peso deve ser inteiro em 0..5; recebido {value!r}."
            )
        weight = int(number)
    else:
        raise TypeError(
            f"{context}: peso deve ser inteiro em 0..5; "
            f"recebido {type(value).__name__}."
        )
    if not MIN_TECH_WEIGHT <= weight <= MAX_TECH_WEIGHT:
        raise ValueError(
            f"{context}: peso {weight} fora do intervalo "
            f"{MIN_TECH_WEIGHT}..{MAX_TECH_WEIGHT}."
        )
    return weight


def _is_weights_config(value: Any) -> bool:
    """Detecta um ``WeightsConfig`` (ou compatível) por atributos."""
    return hasattr(value, "technologies") and hasattr(value, "default_tech_weight")


def _prepare_weights(
    tech_weights: Any, default_weight: int | None
) -> tuple[dict[str, int], dict[str, str], int]:
    """Prepara o mapa de pesos normalizado e o peso padrão.

    Returns:
        Tupla ``(by_key, originals, default)`` em que ``by_key`` mapeia
        nome normalizado -> peso inteiro, ``originals`` mapeia nome
        normalizado -> grafia original (para relatórios/detecção em texto)
        e ``default`` é o peso de tecnologias não listadas.
    """
    explicit_default = default_weight is not None
    if explicit_default:
        default_weight = _coerce_weight(default_weight, "default_weight")
    else:
        default_weight = DEFAULT_TECH_WEIGHT

    if tech_weights is None:
        return {}, {}, default_weight

    if _is_weights_config(tech_weights):
        raw: Mapping[Any, Any] = dict(tech_weights.technologies)
        if not explicit_default:
            default_weight = _coerce_weight(
                tech_weights.default_tech_weight, "default_tech_weight"
            )
    elif isinstance(tech_weights, Mapping):
        raw = dict(tech_weights)
        if not explicit_default:
            # Formato config-like plano: {"technologies": {...},
            # "default_tech_weight": n}. Também aceita um mapa de tecnologia
            # -> peso que inclui a chave "default_tech_weight".
            if "technologies" in raw and isinstance(raw["technologies"], Mapping):
                config_map = dict(raw["technologies"])
                if "default_tech_weight" in raw:
                    default_weight = _coerce_weight(
                        raw["default_tech_weight"], "default_tech_weight"
                    )
                raw = config_map
            elif "default_tech_weight" in raw:
                default_weight = _coerce_weight(
                    raw["default_tech_weight"], "default_tech_weight"
                )
                raw = {
                    key: value
                    for key, value in raw.items()
                    if key != "default_tech_weight"
                }
    else:
        raise TypeError(
            "tech_weights deve ser um mapa tecnologia->peso, um "
            "WeightsConfig ou None; "
            f"recebido {type(tech_weights).__name__}."
        )

    by_key: dict[str, int] = {}
    originals: dict[str, str] = {}
    for tech, weight in raw.items():
        if not isinstance(tech, str):
            raise TypeError(f"chave de tecnologia inválida: {tech!r} (esperado texto).")
        key = normalize_tech_name(tech)
        if not key:
            raise ValueError("tecnologia com nome vazio no mapa de pesos.")
        if key in by_key:
            # Mesma tecnologia em graus de caso diferentes: a primeira
            # ocorrência vence (o loader de config já rejeita duplicatas).
            continue
        by_key[key] = _coerce_weight(weight, f"peso de tecnologia {tech!r}")
        originals[key] = tech

    return by_key, originals, default_weight


def _build_tech_pattern(
    entries: Iterable[tuple[str, str]],
) -> re.Pattern[str]:
    """Compila o padrão de busca de tecnologias com fronteiras seguras.

    Os nomes são ordenados do maior para o menor antes de montar a
    alternância, para que ``C++`` seja casado antes de ``C`` e que nomes
    longos não sejam partido por nomes mais curtos com prefixo.
    """
    ordered = sorted(entries, key=lambda item: len(item[0]), reverse=True)
    alternation = "|".join(re.escape(original) for original, _ in ordered)
    return re.compile(
        rf"(?<!{_WORD_CHAR})(?:{alternation})(?!{_WORD_CHAR})",
        re.IGNORECASE,
    )


def _extract_known_techs(
    text: str,
    by_key: Mapping[str, int],
    originals: Mapping[str, str],
) -> list[str]:
    """Extrai as tecnologias conhecidas de ``texto``, na ordem de aparição.

    A busca é case-insensitive e usa fronteiras que permitem símbolos
    técnicos (``C#``, ``C++``, ``.NET``) sem casar partes de palavras
    maiores (``MySQL`` não casa ``SQL``; ``Google`` não casa ``Go``).
    """
    if not by_key:
        return []

    pattern = _build_tech_pattern((originals[key], key) for key in by_key)
    found: list[str] = []
    seen: set[str] = set()
    for match in pattern.finditer(text):
        key = normalize_tech_name(match.group(0))
        if key in seen:
            continue
        seen.add(key)
        found.append(originals[key])
    return found


def _techs_from_text(
    text: str,
    by_key: Mapping[str, int],
    originals: Mapping[str, str],
) -> list[str]:
    """Converte uma string em tecnologias, reconhecendo texto livre.

    Se o texto inteiro é exatamente uma tecnologia conhecida (ou um único
    token desconhecido, que recebe o peso padrão), ele é usado como tal.
    Caso contrário, extrai as tecnologias conhecidas presentes.
    """
    stripped = text.strip()
    if not stripped:
        return []

    key = normalize_tech_name(stripped)
    if key in by_key:
        return [stripped]

    found = _extract_known_techs(stripped, by_key, originals)
    if found:
        return found

    # Token único desconhecido (ex.: "PHP" ausente do mapa, usando o peso
    # padrão) é tratado como tecnologia; texto com espaços e nenhuma tech
    # conhecida não pode ser interpretado com segurança.
    if "\n" not in stripped and " " not in stripped:
        return [stripped]
    return []


def _coerce_techs(
    value: Any,
    by_key: Mapping[str, int],
    originals: Mapping[str, str],
    field_name: str,
) -> list[str]:
    """Normaliza ``job_techs``/``cv_techs`` para uma lista de strings.

    Aceita ``None`` (vaga/currículo sem stack), strings (texto livre),
    sequências, tuples e conjuntos. Nomes conhecidos entram como
    tecnologias identificadas; itens de texto com techs conhecidas são
    expandidos; nomes desconhecidos sem techs conhecidas permanecem como
    tecnologia única (peso padrão). Duplicatas são preservadas aqui e
    deduplicadas depois, por chave normalizada, em
    :func:`compute_tech_score`.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return _techs_from_text(value, by_key, originals)

    if isinstance(value, Mapping):
        raise TypeError(
            f"{field_name} deve ser uma lista/conjunto de tecnologias "
            "(ou texto), não um mapa tecnologia->peso."
        )

    if isinstance(value, (set, frozenset, Iterable)):
        items = list(value)
    else:
        raise TypeError(
            f"{field_name} deve ser texto, uma sequência de tecnologias "
            f"ou None; recebido {type(value).__name__}."
        )

    result: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise TypeError(
                f"{field_name} deve conter apenas strings de tecnologia; "
                f"recebido {item!r}."
            )
        key = normalize_tech_name(item)
        if not key:
            continue
        if key in by_key:
            # Nome conhecido: entra como tecnologia identificada.
            result.append(item)
            continue
        # Listas normalmente trazem nomes de tecnologia, mas aceitamos também
        # itens de texto livre que contenham techs conhecidas (ex.: uma linha
        # de descrição). Nomes desconhecidos sem techs conhecidas continuam
        # como tecnologia única, recebendo o peso padrão.
        if " " in item or "\n" in item:
            found = _extract_known_techs(item, by_key, originals)
            if found:
                result.extend(found)
                continue
        result.append(item)
    return result


def extract_technologies(
    text: str,
    tech_weights: Mapping[str, int] | Any | None = None,
    *,
    default_weight: int | None = None,
) -> list[str]:
    """Extrai tecnologias conhecidas de um texto.

    Args:
        text: texto da vaga ou do currículo.
        tech_weights: mapa ``tecnologia -> peso``, ``WeightsConfig`` ou
            config-like; serve também como fonte dos nomes conhecidos.
        default_weight: peso padrão (aceito para compatibilidade; a
            extração só devolve nomes conhecidos, então o padrão não
            altera o resultado).

    Returns:
        Lista de nomes de tecnologia (grafia do mapa) encontrados em
        ``texto``, sem duplicatas e na ordem de primeira aparição.
    """
    by_key, originals, _ = _prepare_weights(tech_weights, default_weight)
    return _extract_known_techs(text, by_key, originals)


def compute_tech_score(
    job_techs: Iterable[str] | str | None,
    cv_techs: Iterable[str] | str | None,
    tech_weights: Mapping[str, int] | Any | None = None,
    default_weight: int | None = None,
) -> TechScoreBreakdown:
    """Calcula a aderência ponderada de stack (``s_tech`` em 0..1).

    Aplica a fórmula da US-4.3::

        s_tech = sum(p_k for k in vaga ∩ cv, p_k > 0)
                 / sum(p_k for k in vaga, p_k > 0)

    Tecnologias com peso ``0`` são removidas dos dois lados da fração.
    Se o denominador efetivo for ``0``, retorna exatamente ``0.5``
    (``neutral=True``), sem divisão por zero.

    Args:
        job_techs: tecnologias da vaga (sequência) ou texto livre (string)
            do qual extrair as tecnologias conhecidas. ``None`` = vaga
            sem stack.
        cv_techs: tecnologias do currículo (sequência) ou texto livre.
            ``None`` = currículo sem stack.
        tech_weights: mapa ``tecnologia -> peso`` (0..5), um
            ``WeightsConfig`` ou um dicionário config-like. Tecnologias
            não listadas recebem ``default_weight``.
        default_weight: peso padrão para tecnologias da vaga não listadas
            no mapa (padrão: 1).

    Returns:
        :class:`TechScoreBreakdown` com ``s_tech``, ``found`` (na ordem da
        vaga), ``missing`` (do maior peso para o menor), ``excluded``
        (peso 0) e o flag ``neutral``.

    Raises:
        TypeError: se os tipos de entrada forem inválidos.
        ValueError: se um peso estiver fora de 0..5, não for inteiro ou
            se ``default_weight`` for inválido.
    """
    by_key, originals, default = _prepare_weights(tech_weights, default_weight)
    job_items = _coerce_techs(job_techs, by_key, originals, "job_techs")
    cv_items = _coerce_techs(cv_techs, by_key, originals, "cv_techs")

    cv_keys = {normalize_tech_name(tech) for tech in cv_items}

    found: list[TechMatch] = []
    missing: list[TechMatch] = []
    excluded: list[TechMatch] = []

    seen_job: set[str] = set()
    for tech in job_items:
        key = normalize_tech_name(tech)
        if key in seen_job:
            # Tecnologia repetida na vaga conta uma única vez.
            continue
        seen_job.add(key)

        weight = by_key.get(key, default)
        if weight == 0:
            excluded.append(TechMatch(tech, 0))
        elif key in cv_keys:
            found.append(TechMatch(tech, weight))
        else:
            missing.append(TechMatch(tech, weight))

    # Ordenação exigida pela spec: ausentes do maior peso para o menor.
    # ``sort`` estável mantém a ordem da vaga em empates de peso.
    missing.sort(key=lambda match: match.weight, reverse=True)

    denominator = sum(match.weight for match in found) + sum(
        match.weight for match in missing
    )
    if denominator == 0:
        return TechScoreBreakdown(
            s_tech=NEUTRAL_TECH_SCORE,
            found=found,
            missing=missing,
            excluded=excluded,
            neutral=True,
        )

    numerator = sum(match.weight for match in found)
    # Com inteiros não negativos, numerator <= denominator; o clamp é uma
    # rede de segurança contra arredondamento/entradas inconsistentes.
    score = max(0.0, min(1.0, numerator / denominator))

    return TechScoreBreakdown(
        s_tech=score,
        found=found,
        missing=missing,
        excluded=excluded,
        neutral=False,
    )


# ---------------------------------------------------------------------------
# F4.4 — Régua multi-critério e score final (0 a 100)
# ---------------------------------------------------------------------------
#
# O score final é ``round(100 * sum(w_i * s_i))`` sobre os critérios ativos.
# Critérios sem nota (``None``) ficam inativos e seus pesos são redistribuídos
# proporcionalmente entre os critérios ativos, que passam a somar 1.0.

#: Ordem canônica dos critérios da régua (mesma de config_loader.CRITERIA_ORDER).
CRITERIA_ORDER: tuple[str, ...] = (
    "Tecnologias",
    "Cargo",
    "Nível",
    "Modalidade",
    "Localização",
    "Salário",
)

#: Escala ordenada de senioridade (US-4.4): cada degrau de diferença conta.
SENIORITY_LEVELS: tuple[str, ...] = ("Estágio", "Júnior", "Pleno", "Sênior", "Staff")

#: Aliases de critério aceitos em dicionários de configuração (chaves sem acento).
_CRITERIA_ALIASES: dict[str, str] = {
    "stack": "Tecnologias",
    "techs": "Tecnologias",
    "tecnologias": "Tecnologias",
    "title": "Cargo",
    "titulo": "Cargo",
    "senioridade": "Nível",
    "nivel": "Nível",
    "modelo": "Modalidade",
    "region": "Localização",
    "regiao": "Localização",
    "salary": "Salário",
}

#: Stopwords padrão para a similaridade de Cargo (texto livre).
_DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    [
        "a",
        "o",
        "e",
        "de",
        "da",
        "das",
        "do",
        "dos",
        "em",
        "no",
        "nos",
        "nas",
        "por",
        "para",
        "com",
        "sem",
        "um",
        "uma",
        "uns",
        "umas",
        "ou",
        "mas",
        "que",
        "se",
        "caso",
        "mais",
        "menos",
        "muito",
        "pouco",
        "ja",
        "eh",
        "ser",
        "estar",
        "ter",
        "tem",
        "foi",
        "sou",
        "eu",
        "tu",
        "voce",
        "nosso",
        "nossa",
        "esteesta",
        "estestes",
        "estas",
        "aquele",
        "aquela",
        "quando",
        "onde",
        "como",
        "porque",
        "pois",
        "entao",
        "ainda",
        "tambem",
        "also",
        "the",
        "and",
        "for",
        "with",
        "your",
        "you",
        "are",
        "will",
        "have",
        "has",
        "not",
        "this",
        "that",
        "from",
        "job",
        "position",
        "experience",
        "experienced",
    ]
)


def _is_blank(value: Any) -> bool:
    """True para ``None``, strings vazias ou só espaços."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return False


def _fold_key(value: Any) -> str:
    """Chave de comparação sem acentos e sem caixa (ex.: ``Sênior`` -> ``senior``)."""
    text = _as_text(value).strip().casefold()
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )


def _as_number(value: Any) -> float | None:
    """Converte para float, aceitando números e texto monetário (``R$ 1.234,56``)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, numbers.Real):
        number = float(value)
        return number if math.isfinite(number) else None
    text = _as_text(value).strip()
    if not text:
        return None
    cleaned = (
        text.replace("R$", "").replace("$", "").replace("\u00a0", "").replace(" ", "")
    )
    if "," in cleaned and "." in cleaned:
        # Formato brasileiro: ponto de milhar e vírgula decimal.
        cleaned = cleaned.replace(".", "").replace(",", ".")
    elif "," in cleaned:
        cleaned = cleaned.replace(",", ".")
    try:
        number = float(cleaned)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _seniority_index(value: Any) -> int | None:
    """Índice da senioridade na escala, ou ``None`` quando desconhecida/vazia."""
    if _is_blank(value):
        return None
    key = _fold_key(value)
    for index, level in enumerate(SENIORITY_LEVELS):
        if _fold_key(level) == key:
            return index
    return None


def seniority_score(job_level: Any, cv_level: Any) -> float:
    """Nota de compatibilidade de senioridade (``s_i`` em ``0..1``).

    Compatíveis valem ``1.0``; um degrau de diferença (``Pleno`` vs. ``Sênior``)
    vale ``0.5``; dois ou mais degraus valem ``0.0``. O critério Nível é sempre
    ativo: quando um lado não informa (ou o valor não é reconhecível), a nota
    neutra exata é ``0.5`` — assim o modo puramente textual redistribui apenas
    Modalidade, Localização e Salário, como previsto na US-4.4.
    """
    job_index = _seniority_index(job_level)
    cv_index = _seniority_index(cv_level)
    if job_index is None or cv_index is None:
        return NEUTRAL_TECH_SCORE
    distance = abs(job_index - cv_index)
    if distance == 0:
        return 1.0
    if distance == 1:
        return 0.5
    return 0.0


def _equal_score(job_value: Any, cv_value: Any) -> float | None:
    """``1.0`` quando ambos os lados informam e coincidem; ``None`` se faltar lado."""
    if _is_blank(job_value) or _is_blank(cv_value):
        return None
    return 1.0 if _fold_key(job_value) == _fold_key(cv_value) else 0.0


def salary_score(job_floor: Any, cv_expectation: Any) -> float | None:
    """Nota do critério Salário (``s_i`` em ``0..1``).

    ``1.0`` quando o piso da vaga cobre a pretensão; ``0.0`` quando ficaria
    abaixo; ``None`` quando algum dos dois lados não informa valor (critério
    inativo e redistribuído). A conversão usa
    :func:`parse_salary_amount`, que preserva milhar (``8.000`` -> 8000).
    """
    floor = parse_salary_amount(job_floor)
    expectation = parse_salary_amount(cv_expectation)
    if floor is None or expectation is None:
        return None
    return 1.0 if floor >= expectation else 0.0


@dataclass(frozen=True)
class WeightedAggregate:
    """Resultado detalhado da agregação ponderada (F4.4).

    Attributes:
        total_score: soma ``round(100 * sum(peso_efetivo * s_i))`` limitada a
            ``0..100``.
        effective_weights: pesos renormalizados dos critérios informados na
            régua; somam ``1.0`` entre os ativos e ``0.0`` nos inativos.
        redistributed_criteria: critérios inativos (``s_i`` é ``None``) que
            tiveram peso remanescente redistribuído.
        contributions: contribuição em pontos de cada critério (``None`` quando
            inativo).
    """

    total_score: int
    effective_weights: Mapping[str, float]
    redistributed_criteria: tuple[str, ...]
    contributions: Mapping[str, float | None]


def aggregate_weighted_breakdown(
    criteria_scores: Mapping[str, float | None],
    raw_weights: Mapping[str, float],
) -> WeightedAggregate:
    """Agrega notas ``s_i`` com pesos crus, redistribuindo critérios inativos.

    A soma dos pesos ativos é renormalizada para ``1.0``; critérios com nota
    ``None`` (não mensuráveis) e/ou peso ``0`` deixam de contribuir. Quando não
    há critério ativo, o total é ``0`` e não há divisão por zero.

    Args:
        criteria_scores: mapa ``critério -> s_i`` (``None`` = inativo).
        raw_weights: mapa ``critério -> peso`` cru (não precisa somar 1).

    Returns:
        :class:`WeightedAggregate` com total, pesos efetivos, redistribuídos e
        contribuições.

    Raises:
        ValueError: se um peso for negativo ou não finito.
    """
    scores = {_fold_key(key): value for key, value in dict(criteria_scores).items()}
    items: list[tuple[str, float]] = []
    for key, value in dict(raw_weights).items():
        weight = _as_number(value)
        if weight is None:
            raise ValueError(f"peso de critério inválido: {key!r} ({value!r}).")
        if weight < 0 or not math.isfinite(weight):
            raise ValueError(f"peso de critério inválido: {key!r} ({value!r}).")
        items.append((str(key), weight))

    active = [
        (name, weight)
        for name, weight in items
        if weight > 0 and scores.get(_fold_key(name)) is not None
    ]
    total_weight = sum(weight for _, weight in active)

    effective = {name: 0.0 for name, _ in items}
    contributions: dict[str, float | None] = {}
    if total_weight > 0:
        for name, weight in active:
            effective[name] = weight / total_weight
        for name, _ in items:
            score = scores.get(_fold_key(name))
            contributions[name] = (
                effective[name] * float(score) * 100.0 if score is not None else None
            )

    redistributed = tuple(
        name
        for name, weight in items
        if weight > 0 and scores.get(_fold_key(name)) is None
    )
    total = 0
    if total_weight > 0:
        total = round(
            sum(value for value in contributions.values() if value is not None)
        )
    total = max(0, min(100, total))
    return WeightedAggregate(
        total_score=total,
        effective_weights=effective,
        redistributed_criteria=redistributed,
        contributions=contributions,
    )


def aggregate_weighted_score(
    criteria_scores: Mapping[str, float | None],
    raw_weights: Mapping[str, float],
) -> int:
    """Retorna o score final ``0..100`` (``round(100 * sum(w_i * s_i))``).

    É o envoltório mínimo de :func:`aggregate_weighted_breakdown`; use a versão
    detalhada quando precisar dos pesos efetivos e das contribuições.
    """
    return aggregate_weighted_breakdown(criteria_scores, raw_weights).total_score


@dataclass(frozen=True)
class CriterionScore:
    """Abertura de um critério da régua (F4.4).

    Attributes:
        name: nome canônico do critério.
        s_i: nota normalizada em ``0..1`` ou ``None`` quando inativo.
        peso_original: peso cru informado na configuração.
        peso_efetivo: peso após a redistribuição (soma dos ativos = 1.0).
        contribuicao_pontos: ``peso_efetivo * s_i * 100`` (``None`` se inativo).
        detail: explicação legível do critério.
    """

    name: str
    s_i: float | None
    peso_original: float
    peso_efetivo: float
    contribuicao_pontos: float | None
    detail: str = ""

    @property
    def score(self) -> float | None:
        """Alias de :attr:`s_i` (0..1)."""
        return self.s_i

    @property
    def weight(self) -> float:
        """Peso efetivo (0..1), usado pelo relatório."""
        return self.peso_efetivo


@dataclass(frozen=True)
class MatchResult:
    """Resultado consolidado do score de aderência vaga x currículo (F4.4).

    Attributes:
        total_score: nota final em ``0..100``.
        criteria: abertura por critério (:class:`CriterionScore`).
        redistributed_criteria: critérios inativos cujo peso foi redistribuído.
        matched_keywords: tecnologias da vaga encontradas no currículo.
        missing_keywords: tecnologias da vaga ausentes no currículo.
        notes: observações de transparência (critérios redistribuídos etc.).
    """

    total_score: int
    criteria: tuple[CriterionScore, ...]
    redistributed_criteria: tuple[str, ...] = ()
    matched_keywords: tuple[str, ...] = ()
    missing_keywords: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


def _canonical_criterion_name(name: str) -> str | None:
    """Resolve ``nome`` para o nome canônico da régua (aceita aliases)."""
    key = _fold_key(name)
    for canonical in CRITERIA_ORDER:
        if _fold_key(canonical) == key:
            return canonical
    return _CRITERIA_ALIASES.get(key)


def _criteria_weights(weights_cfg: Any) -> dict[str, float]:
    """Extrai e valida os seis pesos crus da régua, normalizando nomes."""
    if isinstance(weights_cfg, Mapping):
        raw = weights_cfg.get("criteria")
        if not isinstance(raw, Mapping):
            raw = weights_cfg
    else:
        raw = weights_cfg.criteria

    result: dict[str, float] = {}
    for key, value in dict(raw).items():
        canonical = _canonical_criterion_name(str(key))
        if canonical is None:
            raise ValueError(f"critério desconhecido na régua: {key!r}.")
        weight = _as_number(value)
        if weight is None or weight < 0 or not math.isfinite(weight):
            raise ValueError(f"peso de critério inválido: {key!r} ({value!r}).")
        result[canonical] = float(weight)

    missing = [name for name in CRITERIA_ORDER if name not in result]
    if missing:
        raise ValueError(f"régua incompleta; critérios ausentes: {', '.join(missing)}.")
    return result


def _tech_weights(weights_cfg: Any) -> tuple[dict[str, int], int]:
    """Extrai ``(tecnologias, peso_padrão)`` de ``WeightsConfig`` ou de um mapa."""
    if isinstance(weights_cfg, Mapping):
        technologies = weights_cfg.get("technologies") or {}
        default_weight = weights_cfg.get("default_tech_weight", 1)
    else:
        technologies = weights_cfg.technologies
        default_weight = weights_cfg.default_tech_weight
    return dict(technologies), int(default_weight)


def _field(obj: Any, names: Iterable[str], default: Any = None) -> Any:
    """Lê o primeiro campo presente em um dicionário ou em um objeto."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj and obj[name] is not None:
                return obj[name]
        return default
    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    return default


def _criterion_detail(
    name: str,
    s_i: float | None,
    tech: TechScoreBreakdown | None = None,
    job_level: Any = None,
    cv_level: Any = None,
    job_floor: Any = None,
    cv_expectation: Any = None,
    cargo_detail: str | None = None,
    job_modality: Any = None,
    cv_modality: Any = None,
    job_location: Any = None,
    cv_location: Any = None,
    metadata_used: bool = False,
) -> str:
    """Texto explicativo curto para a abertura do critério."""
    if s_i is None:
        return "não informado; peso redistribuído."
    if name == "Cargo" and cargo_detail is not None:
        return cargo_detail
    if name == "Tecnologias" and tech is not None:
        return (
            f"{len(tech.found)} encontrada(s), {len(tech.missing)} ausente(s), "
            f"{len(tech.excluded)} excluída(s) por peso 0."
        )
    if name == "Nível":
        if _is_blank(job_level) or _is_blank(cv_level):
            return "nível não informado."
        return f"vaga={job_level!r}, currículo={cv_level!r}."
    if name == "Salário":
        if job_floor is None or cv_expectation is None:
            return "pretensão/piso não informados."
        return f"piso={job_floor!r}, pretensão={cv_expectation!r}."
    if metadata_used:
        if name == "Modalidade":
            return f"vaga={job_modality!r}, currículo={cv_modality!r}."
        if name == "Localização":
            return f"vaga={job_location!r}, currículo={cv_location!r}."
    if math.isclose(s_i, 1.0, rel_tol=0.0, abs_tol=0.0):
        return "compatível."
    if math.isclose(s_i, 0.0, rel_tol=0.0, abs_tol=0.0):
        return "incompatível."
    return "parcial."


def compute_match_score(
    job: Any,
    cv: Any,
    weights_cfg: Any,
    job_meta: JobMeta | None = None,
    candidate: CandidateProfile | None = None,
) -> MatchResult:
    """Calcula o score final de aderência (0..100) vaga x currículo (F4.4).

    Combina as seis notas ``s_i`` (Tecnologias via :func:`compute_tech_score`,
    Cargo via :func:`cargo_match.evaluate_cargo` — match direto/famílias, com
    fallback TF-IDF para cargos fora da taxonomia, Nível via
    :func:`seniority_score` e Modalidade/Localização/Salário por comparação
    direta) e agrega com :func:`aggregate_weighted_score`, redistribuindo
    automaticamente os pesos dos critérios inativos (metadados não informados).

    Args:
        job: metadados/texto da vaga (dicionário ou objeto). Campos aceitos:
            ``stack``/``technologies``/``techs``, ``title``/``cargo``/``titulo``
            /``text``/``description``, ``seniority``/``nivel``/``nível``/
            ``senior``, ``modality``/``modalidade``/``modelo``,
            ``location``/``localizacao``/``localização``/``region``/``regiao``,
            ``salary_floor``/``salario_minimo``/``salario_min``.
        cv: metadados/texto do currículo, com os mesmos nomes de campo e
            ``salary_expectation``/``salario_pretendido``/``pretensao`` no
            lugar de ``salary_floor``.
        job_meta: metadados opcionais da vaga (``JobMeta``). Quando informado,
            substitui/complementa os campos correspondentes de ``job``.
        candidate: perfil opcional do candidato (``CandidateProfile``). Quando
            informado, fornece listas aceitáveis de nível/modalidade/localização
            e a pretensão salarial mínima.
        weights_cfg: :class:`config_loader.WeightsConfig` ou dicionário com as
            chaves ``criteria`` (seis critérios), ``technologies`` e
            ``default_tech_weight``.

    Returns:
        :class:`MatchResult` com ``total_score``, abertura por critério
        (``peso_original``, ``peso_efetivo``, ``s_i`` e
        ``contribuicao_pontos``) e critérios redistribuídos.

    Raises:
        TypeError: se ``weights_cfg`` tiver tipo incompatível.
        ValueError: se a régua estiver incompleta ou um peso for inválido.
    """
    criteria_weights = _criteria_weights(weights_cfg)
    technologies, default_tech_weight = _tech_weights(weights_cfg)

    tech = compute_tech_score(
        _field(job, ("stack", "technologies", "techs")),
        _field(cv, ("stack", "technologies", "techs")),
        technologies,
        default_tech_weight,
    )

    job_title = _as_text(
        _field(job, ("title", "cargo", "titulo", "text", "description"), "")
    )
    cv_summary = _as_text(
        _field(cv, ("summary", "resumo", "text", "description", "cargo"), "")
    )
    cargo_evaluation = evaluate_cargo(job_title, cv_summary)
    cargo_score = cargo_evaluation.score
    cargo_detail = cargo_evaluation.detail

    metadata_used = job_meta is not None or candidate is not None

    job_level_raw = _field(job, ("seniority", "nivel", "nível", "senior"))
    cv_level_raw = _field(cv, ("seniority", "nivel", "nível", "senior"))
    if metadata_used:
        job_level = (
            job_meta.nivel
            if job_meta is not None and job_meta.nivel is not None
            else job_level_raw
        )
        if candidate is not None and candidate.niveis:
            cv_levels: tuple[Any, ...] = candidate.niveis
        elif cv_level_raw is not None:
            cv_levels = (cv_level_raw,)
        else:
            cv_levels = ()
        level_score_value = level_score(job_level, cv_levels)
        job_level_detail = job_level
        cv_level_detail = cv_levels
    else:
        job_level = job_level_raw
        cv_level = cv_level_raw
        level_score_value = seniority_score(job_level, cv_level)
        job_level_detail = job_level
        cv_level_detail = cv_level

    job_modality_raw = _field(job, ("modality", "modalidade", "modelo"))
    cv_modality_raw = _field(cv, ("modality", "modalidade", "modelo"))
    if metadata_used:
        job_modality = (
            job_meta.modalidade
            if job_meta is not None and job_meta.modalidade is not None
            else job_modality_raw
        )
        if candidate is not None and candidate.modalidades:
            cv_modalities: tuple[Any, ...] = candidate.modalidades
        elif cv_modality_raw is not None:
            cv_modalities = (cv_modality_raw,)
        else:
            cv_modalities = ()
        modality_score_value = modality_score(job_modality, cv_modalities)
        job_modality_detail = job_modality
        cv_modality_detail = cv_modalities
    else:
        job_modality = job_modality_raw
        cv_modality = cv_modality_raw
        modality_score_value = _equal_score(job_modality, cv_modality)
        job_modality_detail = job_modality
        cv_modality_detail = cv_modality

    job_location_raw = _field(
        job, ("location", "localizacao", "localização", "region", "regiao")
    )
    cv_location_raw = _field(
        cv, ("location", "localizacao", "localização", "region", "regiao")
    )
    if metadata_used:
        if job_meta is not None and job_meta.localizacao:
            job_locations: tuple[Any, ...] = job_meta.localizacao
        else:
            job_locations = (job_location_raw,) if job_location_raw is not None else ()
        if candidate is not None and candidate.localizacoes:
            cv_locations: tuple[Any, ...] = candidate.localizacoes
        elif cv_location_raw is not None:
            cv_locations = (cv_location_raw,)
        else:
            cv_locations = ()
        location_score_value = location_score(job_locations, cv_locations)
        job_location_detail = job_locations
        cv_location_detail = cv_locations
    else:
        job_location = job_location_raw
        cv_location = cv_location_raw
        location_score_value = _equal_score(job_location, cv_location)
        job_location_detail = job_location
        cv_location_detail = cv_location

    job_floor_raw = _field(job, ("salary_floor", "salario_minimo", "salario_min"))
    cv_expectation_raw = _field(
        cv, ("salary_expectation", "salario_pretendido", "pretensao")
    )
    if metadata_used:
        job_floor = (
            job_meta.salario_minimo
            if job_meta is not None and job_meta.salario_minimo is not None
            else job_floor_raw
        )
        cv_expectation = (
            candidate.salario_minimo
            if candidate is not None and candidate.salario_minimo is not None
            else cv_expectation_raw
        )
    else:
        job_floor = job_floor_raw
        cv_expectation = cv_expectation_raw
    salary_score_value = salary_score(job_floor, cv_expectation)

    scores = {
        "Tecnologias": tech.s_tech,
        "Cargo": cargo_score,
        "Nível": level_score_value,
        "Modalidade": modality_score_value,
        "Localização": location_score_value,
        "Salário": salary_score_value,
    }

    aggregate = aggregate_weighted_breakdown(scores, criteria_weights)

    criteria: list[CriterionScore] = []
    for name in CRITERIA_ORDER:
        s_i = scores[name]
        effective = float(aggregate.effective_weights.get(name, 0.0))
        criteria.append(
            CriterionScore(
                name=name,
                s_i=s_i,
                peso_original=float(criteria_weights[name]),
                peso_efetivo=effective,
                contribuicao_pontos=(
                    effective * float(s_i) * 100.0 if s_i is not None else None
                ),
                detail=_criterion_detail(
                    name,
                    s_i,
                    tech=tech if name == "Tecnologias" else None,
                    job_level=job_level_detail,
                    cv_level=cv_level_detail,
                    job_floor=job_floor,
                    cv_expectation=cv_expectation,
                    cargo_detail=cargo_detail if name == "Cargo" else None,
                    job_modality=job_modality_detail,
                    cv_modality=cv_modality_detail,
                    job_location=job_location_detail,
                    cv_location=cv_location_detail,
                    metadata_used=metadata_used,
                ),
            )
        )

    notes = tuple(
        f"{name}: não informado; peso redistribuído entre os critérios ativos."
        for name in aggregate.redistributed_criteria
    )

    return MatchResult(
        total_score=aggregate.total_score,
        criteria=tuple(criteria),
        redistributed_criteria=aggregate.redistributed_criteria,
        matched_keywords=tuple(match.tech for match in tech.found),
        missing_keywords=tuple(match.tech for match in tech.missing),
        notes=notes,
    )


# --- F4.1 — pré-processamento bilíngue e extração de keywords ---

_TECH_TOKEN_RE = re.compile(
    r"(?P<tech>C\+\+|C#|\.NET|Node\.js|CI/CD)|(?P<word>\S+)",
    re.IGNORECASE,
)
_PUNCT_STRIP = string.punctuation + "…—–"


def _normalize_lang(lang: str) -> str:
    """Normaliza idioma/variante para a API local de stopwords."""
    if not isinstance(lang, str):
        raise TypeError(
            f"lang deve ser texto ('pt' ou 'en'); recebido {type(lang).__name__}."
        )
    return lang.strip().lower().split("-", 1)[0]


def _tokenize(text: str, stopwords: frozenset[str]) -> list[str]:
    """Tokeniza preservando termos técnicos e removendo stopwords."""
    tokens: list[str] = []
    for match in _TECH_TOKEN_RE.finditer(text):
        if match.group("tech") is not None:
            # Termos técnicos (C#, C++, .NET, Node.js, CI/CD) preservam
            # a pontuação; apenas palavras simples perdem pontuação externa.
            token = match.group("tech")
        else:
            token = (match.group("word") or "").strip(_PUNCT_STRIP)
        if not token:
            continue
        if _fold_key(token) in stopwords:
            continue
        tokens.append(token)
    return tokens


def _ngram_pairs(tokens: list[str]) -> list[tuple[str, str]]:
    """Gera unigramas e bigramas (``(chave_folded, exibicao)``) em ordem."""
    pairs: list[tuple[str, str]] = []
    for index, token in enumerate(tokens):
        pairs.append((_fold_key(token), token))
        if index + 1 < len(tokens):
            following = tokens[index + 1]
            pairs.append(
                (_fold_key(token) + " " + _fold_key(following), f"{token} {following}")
            )
    return pairs


@dataclass(frozen=True)
class KeywordMatch:
    """Resultado da extração de keywords (F4.1)."""

    matched_keywords: tuple[str, ...]
    missing_keywords: tuple[str, ...]

    @property
    def matched(self) -> tuple[str, ...]:
        """Alias de :attr:`matched_keywords`."""
        return self.matched_keywords

    @property
    def missing(self) -> tuple[str, ...]:
        """Alias de :attr:`missing_keywords`."""
        return self.missing_keywords


def extract_keyword_matches(
    job_text: str,
    cv_text: str,
    lang: str = "pt",
) -> KeywordMatch:
    """Extrai keywords encontradas e ausentes entre vaga e currículo.

    Normaliza os textos (via :func:`_as_text`), remove stopwords PT/EN
    (listas embutidas em :mod:`stopwords`, sem downloads), preserva termos
    técnicos (``C#``, ``C++``, ``.NET``, ``Node.js``, ``CI/CD``) e gera
    unigramas e bigramas. A interseção (``vaga ∩ cv``) e a diferença
    (``vaga - cv``) são retornadas em ordem de ocorrência na vaga.

    Args:
        job_text: Texto normalizado da vaga.
        cv_text: Texto normalizado do currículo.
        lang: ``"pt"`` ou ``"en"`` (aceita variantes ``pt-BR``/``en-US``).

    Returns:
        :class:`KeywordMatch` com ``matched_keywords``/``missing_keywords``
        (e aliases ``matched``/``missing``) ordenados por relevância
        (aparecimento na vaga).
    """
    job = _as_text(job_text)
    cv = _as_text(cv_text)
    stopwords = get_stopwords(_normalize_lang(lang))
    job_ngrams = _ngram_pairs(_tokenize(job, stopwords))
    cv_keys = {folded for folded, _ in _ngram_pairs(_tokenize(cv, stopwords))}
    matched = tuple(display for folded, display in job_ngrams if folded in cv_keys)
    missing = tuple(display for folded, display in job_ngrams if folded not in cv_keys)
    return KeywordMatch(matched_keywords=matched, missing_keywords=missing)

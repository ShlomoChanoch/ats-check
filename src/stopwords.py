"""Listas de stopwords embutidas em português e inglês (100% offline).

O módulo não faz downloads em runtime: as listas são constantes no código,
cumprindo o controle da US-4.1 (proibição de ``nltk.download()``). As listas
são deliberadamente enxutas — palavras funcionais que não são termos de vaga
(preposições, artigos, conjunções, pronomes, verbo-auxiliar comum) — e não
contêm nomes de tecnologia, para que ``C#``, ``CI/CD``, ``Go``, ``R`` etc.
nunca sejam removidas por acidente.

As chaves internas são comparadas sem acento e em minúsculas; as listas
públicas (``STOPWORDS_PT``/``STOPWORDS_EN``) mantêm a grafia original para
inspeção e testes.
"""

from __future__ import annotations

import unicodedata
from typing import Final

__all__ = [
    "STOPWORDS",
    "STOPWORDS_EN",
    "STOPWORDS_PT",
    "get_stopwords",
]

#: Stopwords em português (pt-BR incluído).
STOPWORDS_PT: Final[frozenset[str]] = frozenset(
    [
        "a",
        "ao",
        "aquela",
        "aquelas",
        "aquilo",
        "aqueles",
        "as",
        "até",
        "com",
        "como",
        "da",
        "das",
        "de",
        "dela",
        "delas",
        "dele",
        "deles",
        "depois",
        "do",
        "dos",
        "e",
        "ele",
        "ela",
        "eles",
        "elas",
        "em",
        "entre",
        "era",
        "eram",
        "essa",
        "esse",
        "essas",
        "esses",
        "esta",
        "este",
        "estes",
        "estas",
        "está",
        "estava",
        "tinha",
        "foram",
        "havia",
        "há",
        "ia",
        "já",
        "você",
        "vocês",
        "nossa",
        "nossas",
        "nosso",
        "nossos",
        "me",
        "meu",
        "minha",
        "meus",
        "minhas",
        "mais",
        "mal",
        "mas",
        "nem",
        "nunca",
        "nós",
        "nos",
        "o",
        "os",
        "ou",
        "outro",
        "outra",
        "outros",
        "outras",
        "para",
        "pela",
        "pelo",
        "pelas",
        "pelos",
        "por",
        "qual",
        "quais",
        "quem",
        "que",
        "se",
        "sem",
        "ser",
        "só",
        "sua",
        "suas",
        "também",
        "tem",
        "tenha",
        "ter",
        "todos",
        "todas",
        "todo",
        "toda",
        "tu",
        "um",
        "uma",
        "uns",
        "umas",
        "quando",
        "enquanto",
        "onde",
        "porque",
        "porém",
        "ainda",
        "bem",
        "muito",
        "muita",
        "muitos",
        "muitas",
        "pouco",
        "pouca",
        "alguns",
        "algumas",
        "não",
    ]
)

#: Stopwords em inglês (inclui contrações com apóstrofo ASCII).
STOPWORDS_EN: Final[frozenset[str]] = frozenset(
    [
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "aren't",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can't",
        "cannot",
        "could",
        "couldn't",
        "did",
        "didn't",
        "do",
        "does",
        "doesn't",
        "doing",
        "don't",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "hadn't",
        "has",
        "hasn't",
        "have",
        "haven't",
        "having",
        "he",
        "he'd",
        "he'll",
        "he's",
        "her",
        "here",
        "here's",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "how's",
        "i",
        "i'd",
        "i'll",
        "i'm",
        "i've",
        "if",
        "in",
        "into",
        "is",
        "isn't",
        "it",
        "it's",
        "its",
        "itself",
        "let's",
        "me",
        "more",
        "most",
        "mustn't",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "ought",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "shan't",
        "she",
        "she'd",
        "she'll",
        "she's",
        "should",
        "shouldn't",
        "so",
        "some",
        "such",
        "than",
        "that",
        "that's",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "there's",
        "these",
        "they",
        "they'd",
        "they'll",
        "they're",
        "they've",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "wasn't",
        "we",
        "we'd",
        "we'll",
        "we're",
        "we've",
        "were",
        "weren't",
        "what",
        "what's",
        "when",
        "when's",
        "where",
        "where's",
        "which",
        "while",
        "who",
        "who's",
        "whom",
        "why",
        "why's",
        "with",
        "won't",
        "would",
        "wouldn't",
        "you",
        "you'd",
        "you'll",
        "you're",
        "you've",
        "your",
        "yours",
        "yourself",
        "yourselves",
    ]
)

#: Mapa idioma -> lista crua (grafia original).
STOPWORDS: Final[dict[str, frozenset[str]]] = {
    "pt": STOPWORDS_PT,
    "en": STOPWORDS_EN,
}

#: Aliases aceitos na API (``portugues``, ``english`` etc.).
_LANGUAGE_ALIASES: Final[dict[str, str]] = {
    "pt": "pt",
    "por": "pt",
    "portugues": "pt",
    "portuguese": "pt",
    "en": "en",
    "eng": "en",
    "english": "en",
}


def _fold(value: str) -> str:
    """Minúsculas sem diacríticos, usada como chave de comparação."""
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


#: Conjuntos ja normalizados para uso em tempo de execução.
_FOLDED: Final[dict[str, frozenset[str]]] = {
    lang: frozenset(_fold(word) for word in words) for lang, words in STOPWORDS.items()
}


def get_stopwords(lang: str = "pt") -> frozenset[str]:
    """Retorna o conjunto de stopwords do idioma, normalizado para comparação.

    Args:
        lang: ``"pt"``/``"por"``/``"portugues"``/``"portuguese"`` ou
            ``"en"``/``"eng"``/``"english"`` (case-insensitive).

    Returns:
        ``frozenset`` de chaves normalizadas (minúsculas, sem acento).

    Raises:
        ValueError: se o idioma não for suportado.
        TypeError: se ``lang`` não for texto.
    """
    if not isinstance(lang, str):
        raise TypeError(
            f"idioma deve ser texto ('pt' ou 'en'); recebido {type(lang).__name__}."
        )
    key = _LANGUAGE_ALIASES.get(lang.strip().lower())
    if key is None:
        raise ValueError(f"idioma não suportado: {lang!r}; use 'pt' ou 'en'.")
    return _FOLDED[key]

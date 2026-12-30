"""Régua determinística do critério Cargo (0..1).

O Cargo não é apenas TF-IDF: primeiro remove termos de senioridade e depois
classifica o cargo por match direto ou por família/trilha. Cargos fora da
taxonomia caem num fallback TF-IDF determinístico sobre os textos já sem
senioridade.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

__all__ = ["CargoEvaluation", "evaluate_cargo", "strip_seniority"]


@dataclass(frozen=True)
class CargoEvaluation:
    """Resultado da régua de Cargo.

    Attributes:
        score: nota em ``0..1``.
        detail: explicação curta para o relatório.
    """

    score: float
    detail: str


# Senioridade/level. O "lead" é intencionalmente ausente: removê-lo
# transformaria "Tech Lead" em "Tech". Staff e principal entram explicitamente.
_SENIORITY_PATTERNS = (
    re.compile(r"\bjunior\b"),
    re.compile(r"\bjr\b"),
    re.compile(r"\bpleno\b"),
    re.compile(r"\bmid[-\s]?level\b"),
    re.compile(r"\bmid\b"),
    re.compile(r"\bsenior\b"),
    re.compile(r"\bsr\b"),
    re.compile(r"\bestagio\b"),
    re.compile(r"\bintern(?:ship)?\b"),
    re.compile(r"\btrainee\b"),
    re.compile(r"\bstaff\b"),
    re.compile(r"\bprincipal\b"),
)

# Famílias/trilhas. A família cloud só aceita termos de cargo; provedores
# isolados (AWS, GCP, Azure, OCI) não classificam um cargo como cloud.
_FAMILY_PATTERNS: dict[str, tuple[str, ...]] = {
    "infra_ops": (
        r"\bdevops\b",
        r"\bdevsecops\b",
        r"\bsre\b",
        r"\bsite reliability\b",
        r"\bplatform engineer\b",
        r"\binfraestrutura\b",
        r"\binfrastructure\b",
        r"\binfra\b",
    ),
    "cloud": (
        r"\bcloud engineer\b",
        r"\bcloud architect\b",
        r"\bcloudops\b",
        r"\bengenheiro cloud\b",
        r"\barquiteto cloud\b",
    ),
    "data": (
        r"\bdata engineer\b",
        r"\bdata analyst\b",
        r"\bdata scientist\b",
        r"\banalytics engineer\b",
        r"\banalytics\b",
        r"\bengenheiro de dados\b",
        r"\banalista de dados\b",
    ),
    "qa": (
        r"\bqa\b",
        r"\bquality assurance\b",
        r"\btest engineer\b",
        r"\bengenheiro de qualidade\b",
        r"\banalista de qualidade\b",
    ),
    "frontend": (
        r"\bfrontend\b",
        r"\bfront end\b",
        r"\breact\b",
        r"\bangular\b",
        r"\bui engineer\b",
        r"\bdesenvolvedor frontend\b",
    ),
    "backend": (
        r"\bbackend\b",
        r"\bback end\b",
        r"\bdesenvolvedor backend\b",
    ),
    "fullstack": (
        r"\bfullstack\b",
        r"\bfull stack\b",
        r"\bdesenvolvedor fullstack\b",
    ),
    "mobile": (
        r"\bmobile\b",
        r"\bandroid\b",
        r"\bios\b",
        r"\bdesenvolvedor mobile\b",
    ),
    "marketing": (
        r"\bmarketing\b",
        r"\bgrowth\b",
        r"\bdemand generation\b",
        r"\bmarketing executive\b",
    ),
    "finance": (
        r"\bfinance\b",
        r"\baccounting\b",
        r"\bcontabilidade\b",
    ),
    "hr": (
        r"\brecruiter\b",
        r"\bhuman resources\b",
        r"\brh\b",
        r"\bpeople\b",
    ),
    "sales": (
        r"\bsales\b",
        r"\bbusiness development\b",
        r"\bcomercial\b",
    ),
    "security": (
        r"\bsecurity engineer\b",
        r"\bcybersecurity\b",
        r"\binformation security\b",
        r"\bappsec\b",
    ),
    "network": (
        r"\bnetwork engineer\b",
        r"\bnetwork architect\b",
        r"\bnetwork\b",
    ),
    "database": (
        r"\bdatabase engineer\b",
        r"\bdba\b",
        r"\bdatabase administrator\b",
        r"\badministrador de banco de dados\b",
    ),
    "support": (
        r"\bsupport\b",
        r"\bhelp desk\b",
        r"\bservice desk\b",
    ),
    "embedded": (
        r"\bembedded\b",
        r"\bfirmware\b",
    ),
}

# Frases de alto sinal para match direto. "cloud" isolado não está aqui.
_DIRECT_PHRASES = (
    "devops",
    "devsecops",
    "sre",
    "site reliability",
    "platform engineer",
    "cloud engineer",
    "cloud architect",
    "cloudops",
    "engenheiro cloud",
    "arquiteto cloud",
    "infraestrutura",
    "infrastructure",
    "infra",
    "data engineer",
    "data analyst",
    "data scientist",
    "analytics engineer",
    "qa",
    "quality assurance",
    "test engineer",
    "engenheiro de qualidade",
    "analista de qualidade",
    "frontend",
    "front end",
    "react",
    "angular",
    "ui engineer",
    "desenvolvedor frontend",
    "backend",
    "back end",
    "desenvolvedor backend",
    "fullstack",
    "full stack",
    "desenvolvedor fullstack",
    "mobile",
    "android",
    "ios",
    "desenvolvedor mobile",
    "marketing",
    "growth",
    "demand generation",
    "finance",
    "accounting",
    "contabilidade",
    "recruiter",
    "human resources",
    "rh",
    "people",
    "sales",
    "business development",
    "comercial",
    "security engineer",
    "cybersecurity",
    "information security",
    "appsec",
    "network engineer",
    "network architect",
    "network",
    "database engineer",
    "dba",
    "database administrator",
    "administrador de banco de dados",
    "support",
    "help desk",
    "service desk",
    "embedded",
    "firmware",
)

_FAMILY_RELATED: dict[frozenset[str], float] = {
    frozenset({"infra_ops", "cloud"}): 0.7,
    frozenset({"backend", "fullstack"}): 0.7,
    frozenset({"frontend", "fullstack"}): 0.7,
}


def _normalize_text(text: str) -> str:
    """Normaliza texto para comparação de cargos (sem acentos/caixa)."""
    value = "" if text is None else str(text)
    value = unicodedata.normalize("NFKC", value).casefold()
    decomposed = unicodedata.normalize("NFKD", value)
    value = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def strip_seniority(text: str) -> str:
    """Remove termos de senioridade/level do texto.

    ``lead`` não é removido de forma irrestrita: ``Tech Lead`` permanece
    ``tech lead``. ``staff`` e ``principal`` são removidos como nível.
    """
    normalized = _normalize_text(text)
    for pattern in _SENIORITY_PATTERNS:
        normalized = pattern.sub(" ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _families(text: str) -> frozenset[str]:
    """Retorna as famílias conhecidas presentes no texto normalizado."""
    families: set[str] = set()
    for family, patterns in _FAMILY_PATTERNS.items():
        if any(re.search(pattern, text) for pattern in patterns):
            families.add(family)
    return frozenset(families)


def _shared_direct_phrase(job_text: str, cv_text: str) -> str | None:
    """Retorna a primeira frase de alto sinal presente nos dois textos."""
    for phrase in _DIRECT_PHRASES:
        if phrase in job_text and phrase in cv_text:
            return phrase
    return None


def _related_score(
    job_families: frozenset[str],
    cv_families: frozenset[str],
) -> tuple[float, str, str] | None:
    """Retorna a melhor relação entre famílias distintas, se houver."""
    best: tuple[float, str, str] | None = None
    for family_a in job_families:
        for family_b in cv_families:
            if family_a == family_b:
                continue
            pair = frozenset({family_a, family_b})
            score = _FAMILY_RELATED.get(pair)
            if score is not None and (best is None or score > best[0]):
                best = (score, family_a, family_b)
    return best


def _tfidf_fallback(job_text: str, cv_text: str) -> float:
    """Fallback TF-IDF para cargos fora da taxonomia (imports tardios)."""
    from .matcher import _DEFAULT_STOPWORDS, compute_tfidf_cosine

    return compute_tfidf_cosine(job_text, cv_text, _DEFAULT_STOPWORDS)


def evaluate_cargo(job_title: str, cv_summary: str) -> CargoEvaluation:
    """Avalia a aderência de Cargo com a régua determinística.

    Removida a senioridade, a função procura match direto por frase de alto
    sinal; depois usa famílias/trilhas (0.9 na mesma família, 0.7 em famílias
    relacionadas e 0.0 em áreas distintas). Se algum cargo for desconhecido,
    cai no fallback TF-IDF determinístico.
    """
    job_text = strip_seniority(job_title)
    cv_text = strip_seniority(cv_summary)

    if not job_text or not cv_text:
        return CargoEvaluation(
            0.0,
            "sem termo de cargo após remoção de senioridade.",
        )

    direct = _shared_direct_phrase(job_text, cv_text)
    if direct is not None:
        return CargoEvaluation(1.0, f"match direto: {direct}.")

    job_families = _families(job_text)
    cv_families = _families(cv_text)

    if job_families and cv_families:
        shared = job_families & cv_families
        if shared:
            return CargoEvaluation(
                0.9,
                f"mesma família: {', '.join(sorted(shared))}.",
            )

        related = _related_score(job_families, cv_families)
        if related is not None:
            score, family_a, family_b = related
            return CargoEvaluation(
                score,
                f"famílias relacionadas: {family_a} ↔ {family_b}.",
            )

        return CargoEvaluation(
            0.0,
            "áreas distintas: "
            f"{', '.join(sorted(job_families))} vs "
            f"{', '.join(sorted(cv_families))}.",
        )

    return CargoEvaluation(
        _tfidf_fallback(job_text, cv_text),
        "fallback TF-IDF (cargos fora da taxonomia).",
    )

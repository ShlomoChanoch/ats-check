"""Extração determinística de título, resumo, nível e stack para o matcher.

O contrato é: ``cli.py`` passa textos crus e este módulo devolve dicionários
estruturados (``title``, ``summary``, ``nivel``, ``stack``). Assim o matcher
não cai no fallback de texto completo para Cargo e não zera Tecnologias quando
o ``weights.yaml`` tem ``technologies`` vazio.

Cabeçalhos em português e inglês são aceitos, preservando a paridade de
``--lang en``. Nível é apenas extraído de rótulo explícito; não inferimos
senioridade a partir de título ou anos de experiência.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from src.tech_vocab import extract_technologies

_JOB_TITLE_LABELS = (
    "cargo",
    "job title",
    "job role",
    "role",
    "title",
)

_JOB_LEVEL_LABELS = (
    "nível de experiência",
    "nivel de experiencia",
    "experience level",
    "seniority",
    "level",
)

_CV_SUMMARY_LABELS = (
    "professional summary",
    "summary",
    "profile",
    "resumo",
)

_CV_LEVEL_LABELS = (
    "nível",
    "nivel",
    "seniority",
    "experience level",
    "level",
)

_SECTION_HEADINGS = {
    "competencias",
    "skills",
    "experiencia",
    "experience",
    "reconhecimento",
    "certificacoes",
    "certifications",
    "formacao",
    "education",
    "idiomas",
    "languages",
    "projetos",
    "projects",
    "resumo",
    "summary",
    "profile",
}

_LEVEL_ALIASES = {
    "estágio": "Estágio",
    "intern": "Estágio",
    "internship": "Estágio",
    "trainee": "Estágio",
    "júnior": "Júnior",
    "junior": "Júnior",
    "pleno": "Pleno",
    "mid-level": "Pleno",
    "mid level": "Pleno",
    "mid": "Pleno",
    "middle": "Pleno",
    "sênior": "Sênior",
    "senior": "Sênior",
    "staff": "Staff",
}


@dataclass(frozen=True)
class MatchInputs:
    """Inputs estruturados para ``compute_match_score``."""

    job: dict[str, Any]
    cv: dict[str, Any]
    warnings: tuple[str, ...] = ()


def _normalize_label(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().strip()


def _strip_markdown_label(line: str) -> str:
    line = line.strip()
    line = re.sub(r"^#{1,6}\s*", "", line)
    line = line.replace("**", "").replace("__", "").replace("`", "")
    return line.strip()


def _clean_value(value: str) -> str:
    value = value.strip()
    value = re.sub(r"^[-*•]\s+", "", value)
    value = re.sub(r"^[-–—]\s*", "", value)
    value = value.strip("*_`")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _clean_paragraph_line(line: str) -> str:
    line = _strip_markdown_label(line).strip()
    line = re.sub(r"^[-*•]\s+", "", line)
    line = re.sub(r"\s+", " ", line)
    return line.strip()


def _looks_like_contact(text: str) -> bool:
    return bool(
        re.search(
            r"(@|linkedin|github|http|www|\btelefone\b|\bphone\b|\+?\d[\d\s().-]{7,})",
            text,
            re.IGNORECASE,
        )
    )


def _looks_like_name_or_contact(text: str) -> bool:
    if len(text) > 80:
        return False
    if "·" in text or "|" in text:
        return False
    return not re.search(r"[.!?]$", text)


def _is_section_heading(text: str) -> bool:
    if len(text) > 80:
        return False
    if _normalize_label(text) in _SECTION_HEADINGS:
        return True
    return bool(re.fullmatch(r"[A-Z][A-Z0-9 /&()+\-.]{2,}", text))


def _make_label_regex(labels: tuple[str, ...]) -> re.Pattern[str]:
    alternation = "|".join(
        re.escape(label) for label in sorted(labels, key=len, reverse=True)
    )
    return re.compile(
        rf"^\s*[^\w\s]*[\s>]*?(?P<label>{alternation})\s*:?\s*(?P<value>.*)$",
        re.IGNORECASE | re.UNICODE,
    )


_JOB_TITLE_RE = _make_label_regex(_JOB_TITLE_LABELS)
_JOB_LEVEL_RE = _make_label_regex(_JOB_LEVEL_LABELS)
_CV_SUMMARY_RE = _make_label_regex(_CV_SUMMARY_LABELS)
_CV_LEVEL_RE = _make_label_regex(_CV_LEVEL_LABELS)


def _label_value(lines: list[str], regex: re.Pattern[str]) -> tuple[str, int]:
    for index, raw in enumerate(lines):
        line = _strip_markdown_label(raw)
        match = regex.match(line)
        if not match:
            continue
        inline = _clean_value(match.group("value"))
        if inline:
            return inline, index
        for next_index in range(index + 1, len(lines)):
            candidate = _strip_markdown_label(lines[next_index]).strip()
            if not candidate:
                continue
            if candidate.startswith("#"):
                continue
            return _clean_value(candidate), next_index
        return "", index
    return "", -1


def _paragraph_after(lines: list[str], index: int) -> str:
    collected: list[str] = []
    for raw in lines[index + 1 :]:
        line = _strip_markdown_label(raw).strip()
        if not line:
            if collected:
                break
            continue
        if line.startswith("#") or _is_section_heading(line):
            break
        collected.append(_clean_paragraph_line(line))
        if sum(len(part) for part in collected) >= 1200:
            break
    return " ".join(collected).strip()


def _fallback_paragraph(lines: list[str]) -> str:
    start = 0
    for index, raw in enumerate(lines[:4]):
        line = _strip_markdown_label(raw).strip()
        if not line or line.startswith("#"):
            continue
        if index < 3 and _looks_like_name_or_contact(line):
            start = index + 1
            continue
        break

    collected: list[str] = []
    for raw in lines[start:]:
        line = _strip_markdown_label(raw).strip()
        if not line:
            if collected:
                break
            continue
        if line.startswith("#") or _is_section_heading(line):
            break
        collected.append(_clean_paragraph_line(line))
        if sum(len(part) for part in collected) >= 1200:
            break
    return " ".join(collected).strip()


def _extract_headline(lines: list[str]) -> str:
    for raw in lines[:15]:
        line = _strip_markdown_label(raw).strip()
        if not line or line.startswith("#"):
            continue
        if len(line) > 160:
            continue
        if "·" not in line and "|" not in line:
            continue
        if _looks_like_contact(line) or _is_section_heading(line):
            continue
        return _clean_value(line)
    return ""


def _extract_cv_summary(text: str, warnings: list[str] | None = None) -> str:
    lines = text.splitlines()
    headline = _extract_headline(lines)
    if headline:
        return headline

    label, index = _label_value(lines, _CV_SUMMARY_RE)
    if label:
        paragraph = _paragraph_after(lines, index)
        if paragraph:
            return paragraph

    if warnings is not None:
        warnings.append(
            "Não encontrei resumo/destaque do currículo; usei o primeiro parágrafo."
        )
    return _fallback_paragraph(lines)


def _extract_job_title(text: str, warnings: list[str] | None = None) -> str:
    lines = text.splitlines()
    title, _ = _label_value(lines, _JOB_TITLE_RE)
    if title:
        return title

    if warnings is not None:
        warnings.append(
            "Não encontrei a seção de cargo; usei a primeira linha como título."
        )

    for raw in lines:
        line = _strip_markdown_label(raw).strip()
        if not line:
            continue
        if line.startswith("#"):
            if "cargo" in line.casefold() or "role" in line.casefold():
                continue
            if len(line) <= 120:
                return _clean_value(line)[:300]
            continue
        return _clean_value(line)[:300]
    return _clean_value(text)[:300]


def _canonical_level(value: str) -> str | None:
    if not value:
        return None
    candidate = re.split(r"[\(\[]", value, maxsplit=1)[0].strip()
    key = unicodedata.normalize("NFKC", candidate).casefold().strip()
    return _LEVEL_ALIASES.get(key)


def _extract_job_level(text: str) -> str | None:
    lines = text.splitlines()
    value, _ = _label_value(lines, _JOB_LEVEL_RE)
    return _canonical_level(value)


def _extract_cv_level(text: str) -> str | None:
    lines = text.splitlines()
    value, _ = _label_value(lines, _CV_LEVEL_RE)
    return _canonical_level(value)


def _as_text(value: str | Mapping[str, Any]) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping) and isinstance(value.get("text"), str):
        return value["text"]
    raise TypeError("esperado str ou mapping com chave 'text'")


def build_match_inputs(
    job_input: str | Mapping[str, Any],
    cv_input: str | Mapping[str, Any],
    tech_weights: Mapping[str, int] | None = None,
) -> MatchInputs:
    """Constrói os inputs estruturados a partir de textos ou ``{"text": ...}``.

    Os campos ``title``/``summary``/``nivel``/``stack`` são sempre entregues;
    quando não há conteúdo, o valor é vazio/``None`` e um aviso é emitido, em
    vez de usar o texto completo como título/resumo.
    """
    job_text = _as_text(job_input)
    cv_text = _as_text(cv_input)
    warnings: list[str] = []

    job_title = _extract_job_title(job_text, warnings)
    job_level = _extract_job_level(job_text)

    cv_summary = _extract_cv_summary(cv_text, warnings)
    cv_level = _extract_cv_level(cv_text)

    job_techs = extract_technologies(job_text, tech_weights)
    cv_techs = extract_technologies(cv_text, tech_weights)

    if not job_techs:
        warnings.append(
            "Nenhuma tecnologia reconhecida na vaga; Tecnologias ficará neutra."
        )
    if not cv_techs:
        warnings.append(
            "Nenhuma tecnologia reconhecida no currículo; Tecnologias ficará neutra."
        )

    job = {
        "text": job_text,
        "title": job_title,
        "nivel": job_level,
        "stack": job_techs,
    }
    cv = {
        "text": cv_text,
        "summary": cv_summary,
        "nivel": cv_level,
        "stack": cv_techs,
    }
    return MatchInputs(job=job, cv=cv, warnings=tuple(warnings))

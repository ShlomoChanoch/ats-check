"""Metadados opcionais de vaga e perfil do candidato.

Este módulo concentra a leitura/validação de ``--job-meta`` e do bloco
``candidate:`` e a normalização determinística usada pelo matcher. Tudo é
opt-in: sem esses objetos, ``compute_match_score`` continua no caminho antigo.
"""

from __future__ import annotations

import json
import math
import numbers
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LEVEL_ALIASES = {
    "estagio": "Estágio",
    "estágio": "Estágio",
    "intern": "Estágio",
    "interno": "Estágio",
    "trainee": "Estágio",
    "junior": "Júnior",
    "júnior": "Júnior",
    "estagio / junior": "Júnior",
    "estágio / júnior": "Júnior",
    "pleno": "Pleno",
    "senior": "Sênior",
    "sênior": "Sênior",
    "senior / lideranca": "Sênior",
    "sênior / lideranca": "Sênior",
    "staff": "Staff",
}

LOCATION_ALIASES = {
    "sao paulo": "sao_paulo_sp",
    "sp": "sao_paulo_sp",
    "sao paulo sp": "sao_paulo_sp",
    "br": "brasil",
    "brazil": "brasil",
    "brasil": "brasil",
    "latam": "latam",
    "latin america": "latam",
    "worldwide": "worldwide",
    "mundial": "worldwide",
}

LOCATION_RANKS = {
    "sao_paulo_sp": 0,
    "brasil": 1,
    "latam": 2,
    "worldwide": 3,
}


def _fold(text: str) -> str:
    """Remove acentos, caixa e espaços nas pontas."""
    normalized = unicodedata.normalize("NFKD", text)
    without_accents = "".join(
        character for character in normalized if not unicodedata.combining(character)
    )
    return without_accents.casefold().strip()


def _normalize_location_key(text: str) -> str:
    folded = _fold(text)
    folded = re.sub(r"[^\w\s]", " ", folded, flags=re.UNICODE)
    folded = re.sub(r"\s+", " ", folded).strip()
    return LOCATION_ALIASES.get(folded, folded)


def _split_locations(value: Any) -> tuple[str, ...]:
    """Divide strings por ``,``/``;`` e normaliza cada localização."""
    if value is None:
        return ()
    if isinstance(value, str):
        raw_parts = re.split(r"[,;]", value)
    elif isinstance(value, (list, tuple)):
        raw_parts: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise TypeError("localizacao deve conter apenas strings.")
            raw_parts.extend(re.split(r"[,;]", item))
    else:
        raise TypeError("localizacao deve ser string ou lista de strings.")

    result: list[str] = []
    for part in raw_parts:
        key = _normalize_location_key(part)
        if key and key not in result:
            result.append(key)
    return tuple(result)


def _normalize_level(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        return None
    key = re.sub(r"\s+", " ", _fold(value)).strip()
    return LEVEL_ALIASES.get(key, value.strip())


def _normalize_modality(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        return None

    text = _fold(value)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()

    patterns = (
        (re.compile(r"hibrid|hybrid"), "hibrido"),
        (re.compile(r"remot|home\s*office"), "remoto"),
        (re.compile(r"presencial|on\s*site"), "presencial"),
    )
    matches: list[tuple[int, int, str]] = []
    for pattern, canonical in patterns:
        for match in pattern.finditer(text):
            matches.append((match.start(), match.end(), canonical))
    if not matches:
        return text
    return min(matches)[2]


def _optional_text(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} deve ser uma string não vazia ou ausente.")
    return value.strip()


def _optional_salary(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} deve ser um número finito maior que zero.")
    salary = float(value)
    if not math.isfinite(salary) or salary <= 0:
        raise ValueError(f"{name} deve ser um número finito maior que zero.")
    return salary


def _parse_candidate_list(value: Any, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"candidate.{name} deve ser uma lista não vazia.")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"candidate.{name} deve conter apenas strings não vazias.")
    return tuple(value)


def parse_candidate(raw: Mapping[str, Any]) -> CandidateProfile:
    """Valida e normaliza o bloco ``candidate:`` de ``weights.yaml``."""
    if not isinstance(raw, Mapping):
        raise TypeError("candidate deve ser um mapa YAML.")

    allowed = {"niveis", "modalidades", "localizacoes", "salario_minimo"}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(
            f"chaves desconhecidas em candidate: {', '.join(sorted(unknown))}. "
            f"Chaves aceitas: {', '.join(sorted(allowed))}."
        )

    niveis_raw = _parse_candidate_list(raw.get("niveis"), "niveis")
    modalidades_raw = _parse_candidate_list(raw.get("modalidades"), "modalidades")
    localizacoes_raw = _parse_candidate_list(raw.get("localizacoes"), "localizacoes")

    niveis = tuple(
        level for level in (_normalize_level(item) for item in niveis_raw) if level
    )
    modalidades = tuple(
        modality
        for modality in (_normalize_modality(item) for item in modalidades_raw)
        if modality
    )
    localizacoes: list[str] = []
    for item in localizacoes_raw:
        for location in _split_locations(item):
            if location not in localizacoes:
                localizacoes.append(location)
    salario = _optional_salary(raw.get("salario_minimo"), "candidate.salario_minimo")

    return CandidateProfile(
        niveis=niveis,
        modalidades=modalidades,
        localizacoes=tuple(localizacoes),
        salario_minimo=salario,
    )


def load_job_meta(path: str | Path) -> JobMeta:
    """Lê e valida o JSON opcional de metadados da vaga."""
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"arquivo --job-meta não encontrado: {source}.") from None
    except OSError as exc:
        raise ValueError(f"não foi possível ler --job-meta '{source}': {exc}.") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"--job-meta '{source}' não está em UTF-8.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"--job-meta '{source}' não é JSON válido: {exc}.") from exc

    if not isinstance(raw, dict):
        raise TypeError("--job-meta deve ser um objeto JSON.")

    allowed = {"nivel", "modalidade", "localizacao", "salario_minimo"}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(
            f"chaves desconhecidas em --job-meta: {', '.join(sorted(unknown))}. "
            f"Chaves aceitas: {', '.join(sorted(allowed))}."
        )

    nivel_value = _optional_text(raw.get("nivel"), "nivel")
    modalidade_value = _optional_text(raw.get("modalidade"), "modalidade")
    localizacao_value = raw.get("localizacao")
    if localizacao_value is None:
        localizacao: tuple[str, ...] = ()
    else:
        localizacao = _split_locations(localizacao_value)
        if not localizacao:
            raise ValueError("localizacao deve conter ao menos uma localização.")

    return JobMeta(
        nivel=_normalize_level(nivel_value) if nivel_value is not None else None,
        modalidade=(
            _normalize_modality(modalidade_value)
            if modalidade_value is not None
            else None
        ),
        localizacao=localizacao,
        salario_minimo=_optional_salary(raw.get("salario_minimo"), "salario_minimo"),
    )


@dataclass(frozen=True)
class JobMeta:
    """Metadados da vaga aceitos em ``--job-meta``."""

    nivel: str | None = None
    modalidade: str | None = None
    localizacao: tuple[str, ...] = ()
    salario_minimo: float | None = None


@dataclass(frozen=True)
class CandidateProfile:
    """Perfil do candidato aceito no bloco ``candidate:``."""

    niveis: tuple[str, ...] = ()
    modalidades: tuple[str, ...] = ()
    localizacoes: tuple[str, ...] = ()
    salario_minimo: float | None = None


def location_score(job_locations: Any, candidate_locations: Any) -> float | None:
    """Pontua localização direcional: a vaga cobre a região do candidato.

    ``sao_paulo_sp`` (0) está contido em ``brasil`` (1), que está contido em
    ``latam`` (2), que está contido em ``worldwide`` (3). A vaga só alcança o
    candidato quando a região da vaga é igual ou mais ampla.
    """
    job_values = _split_locations(job_locations)
    candidate_values = _split_locations(candidate_locations)
    if not job_values or not candidate_values:
        return None
    for job in job_values:
        for candidate in candidate_values:
            if job == candidate:
                return 1.0
            job_rank = LOCATION_RANKS.get(job)
            candidate_rank = LOCATION_RANKS.get(candidate)
            if (
                job_rank is not None
                and candidate_rank is not None
                and job_rank >= candidate_rank
            ):
                return 1.0
    return 0.0


def modality_score(job_modality: Any, candidate_modalities: Any) -> float | None:
    """Pontua modalidade por valor canônico (qualquer valor do candidato)."""
    if job_modality is None:
        return None
    if candidate_modalities is None:
        return None
    if isinstance(candidate_modalities, (list, tuple)):
        values = candidate_modalities
    else:
        values = (candidate_modalities,)
    if not values:
        return None
    job_key = _normalize_modality(job_modality)
    if job_key is None:
        return None
    candidate_keys = {
        key for key in (_normalize_modality(item) for item in values) if key is not None
    }
    if not candidate_keys:
        return None
    return 1.0 if job_key in candidate_keys else 0.0


def level_score(job_level: Any, candidate_levels: Any) -> float:
    """Pontua Nível pelo melhor nível aceito pelo candidato."""
    if job_level is None:
        return 0.5
    if candidate_levels is None:
        return 0.5
    if isinstance(candidate_levels, (list, tuple)):
        values = candidate_levels
    else:
        values = (candidate_levels,)
    if not values:
        return 0.5
    return max(_seniority_distance(job_level, candidate) for candidate in values)


def _seniority_distance(job_level: Any, candidate_level: Any) -> float:
    try:
        from .matcher import seniority_score
    except ImportError:  # import direto (os testes inserem src/ no sys.path)
        from matcher import seniority_score

    if job_level is None or candidate_level is None:
        return 0.5
    return seniority_score(str(job_level), str(candidate_level))


def parse_salary_amount(value: Any) -> float | None:
    """Converte valores monetários/texto para float, preservando milhar.

    Regras determinísticas:
    - ``R$``/``BRL``/``$`` e espaços são removidos;
    - com ``.`` e ``,``, o separador mais à direita é decimal;
    - só ``.``: padrão de milhar ``\\d{1,3}(\\.\\d{3})+`` vira milhar;
    - só ``,``: padrão de milhar ``\\d{1,3}(,\\d{3})+`` vira milhar;
    - sufixos/quantificadores/intervalas/moedas estrangeiras são rejeitados.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, numbers.Real):
        amount = float(value)
        return amount if math.isfinite(amount) else None
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text:
        return None
    text = text.replace("R$", "").replace("BRL", "").replace("$", "")
    text = text.replace("\u00a0", "").replace(" ", "")
    if not text:
        return None
    if not re.fullmatch(r"[+-]?[0-9.,]+", text):
        return None

    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            # O ponto é decimal; a vírgula é separador de milhar.
            text = text.replace(",", "")
    elif "," in text:
        if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+", text):
            text = text.replace(",", "")
        else:
            text = text.replace(",", ".")
    elif "." in text and re.fullmatch(r"[+-]?\d{1,3}(?:\.\d{3})+", text):
        text = text.replace(".", "")

    try:
        amount = float(text)
    except ValueError:
        return None
    return amount if math.isfinite(amount) else None

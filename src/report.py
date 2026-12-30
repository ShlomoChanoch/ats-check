"""Geração do relatório em Markdown para o ATS-Check (US-5.2 / F5.2).

Este módulo serializa, em Markdown válido para GitHub, VS Code e Obsidian, os
resultados de ``rules_engine.py`` (checklist de regras e notas por parser) e de
``matcher.py`` (score da vaga por critério e palavras-chave).

Contrato público::

    render_markdown_report(ats_report, match_result) -> str
    write_markdown_report(ats_report, match_result, out_path) -> Path

A função de renderização é pura (não lê nem escreve arquivos) e aceita os
dataclasses definidas neste módulo ou objetos equivalentes por duck typing
(dataclasses, objetos Python ou dicionários). Isso permite que o motor de regras
e o matcher publicem seus próprios tipos mais adiante sem quebrar o relatório.

Regras de qualidade implementadas aqui:

* as cinco seções obrigatórias ficam sempre presentes;
* a nota de transparência é obrigatória e explica que as notas por parser são
  estimativas baseadas em regras documentadas e não garantem aprovação;
* ``None`` e valores não finitos nunca aparecem crus: são exibidos como
  ``n/d``;
* células de tabela escapam ``|`` e quebras de linha, evitando tabelas quebradas;
* ``write_markdown_report`` cria os diretórios pais com
  ``mkdir(parents=True, exist_ok=True)`` e grava UTF-8 com LF.
"""

from __future__ import annotations

import json
import math
import numbers
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

__all__ = [
    "ATSReport",
    "CriterionResult",
    "KeywordItem",
    "render_json_report",
    "render_markdown_report",
    "render_terminal_summary",
    "write_json_report",
    "write_markdown_report",
]

#: Valor exibido quando um campo é nulo, inexistente ou não mensurável.
ND = "n/d"

#: Rótulos em português das regras estruturais (usados quando o resultado não
#: traz um rótulo próprio).
RULE_LABELS: dict[str, str] = {
    "rende_texto": "Rende texto",
    "uma_coluna_so": "Uma coluna só",
    "sem_tabela_caixa_texto": "Sem tabela / caixa de texto",
    "cabecalhos_reconheciveis": "Cabeçalhos reconhecíveis",
    "contato_no_corpo": "Contato no corpo",
    "datas_consistentes": "Datas consistentes",
}

#: Rótulos dos critérios da régua de aderência.
CRITERIA_LABELS: dict[str, str] = {
    "Tecnologias": "Tecnologias (stack)",
    "Cargo": "Cargo / título",
    "Nível": "Nível / senioridade",
    "Modalidade": "Modalidade",
    "Localização": "Localização / região",
    "Salário": "Salário",
}

_TRANSPARENCY_PARAGRAPH = (
    "As notas por parser (Workday, Greenhouse, Taleo, Lever, iCIMS, Resume "
    "Matcher e open-resume) são **estimativas** calculadas a partir das regras "
    "documentadas de leitura e de legibilidade ATS aplicadas ao texto extraído. "
    "Elas **não garantem aprovação** em nenhum sistema real e não substituem a "
    "leitura humana do recrutador: cada ATS tem seus próprios filtros, ordenação, "
    "parsing e critérios, que podem produzir resultados diferentes."
)


# ---------------------------------------------------------------------------
# Contratos de dados
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CriterionResult:
    """Abertura de um critério do Score da Vaga.

    Atributos:
        name: nome do critério (ex.: ``Tecnologias``).
        weight: peso normalizado no intervalo ``0..1`` (ou já em percentual).
        score: nota normalizada do critério; o renderizador aceita ``0..1``
            ou ``0..100`` e sempre converte para 0-100 na exibição.
        detail: explicação opcional do critério.
    """

    name: str
    weight: float | None = None
    score: float | None = None
    detail: str = ""

    @property
    def score_100(self) -> int | None:
        """Nota do critério em 0-100, ou ``None`` para ``n/d``."""
        return _to_100(self.score)

    @property
    def points(self) -> int | None:
        """Contribuição do critério para o total (0-100), se calculável."""
        if self.weight is None or self.score_100 is None:
            return None
        return round(100 * float(self.weight) * self.score_100 / 100)


@dataclass(frozen=True)
class KeywordItem:
    """Palavra-chave encontrada ou ausente, com seu peso na régua."""

    keyword: str
    weight: float = 1.0


@dataclass(frozen=True)
class ATSReport:
    """Resultado consolidado do motor de regras (entrada do relatório).

    Atributos:
        overall_score: nota geral de legibilidade/parsagem em 0-100 ou ``None``.
        parser_scores: mapa ``nome_do_parser -> nota`` (0-100 ou ``None``).
        rules: resultados de regra (``RuleResult`` ou dicionários compatíveis).
        rules_total: quantidade total de regras esperadas (opcional).
        rules_measurable: quantas regras têm nota 0-100 (opcional).
        resume, job: nomes/descrições dos arquivos (opcionais).
        language: idioma da análise (``pt``/``en``).
        generated_at: timestamp ISO 8601 (opcional; ``write_markdown_report``
            preenche quando vazio).
        weights_source, parsers_source: caminhos de configuração (opcionais).
        notes: observações adicionais a exibir no rodapé da seção 1.
    """

    overall_score: int | None = None
    parser_scores: Mapping[str, int | None] = None
    rules: Sequence[Any] = ()
    rules_total: int | None = None
    rules_measurable: int | None = None
    resume: str = ""
    job: str = ""
    language: str = "pt"
    generated_at: str = ""
    weights_source: str = ""
    parsers_source: str = ""
    notes: Sequence[str] = ()


@dataclass(frozen=True)
class MatchResult:
    """Resultado consolidado do motor de aderência vaga x currículo."""

    total_score: int | None = None
    criteria: Sequence[Any] = ()
    matched_keywords: Sequence[Any] = ()
    missing_keywords: Sequence[Any] = ()
    redistributed_criteria: Sequence[str] = ()
    notes: Sequence[str] = ()


# ---------------------------------------------------------------------------
# Leitura tolerante de objetos, dicionários e dataclasses
# ---------------------------------------------------------------------------


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Lê ``name`` de um dicionário ou atributo de objeto."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _get_any(obj: Any, names: Sequence[str], default: Any = None) -> Any:
    """Retorna o primeiro valor não nulo entre vários nomes de campo."""
    for name in names:
        value = _get(obj, name)
        if value is not None:
            return value
    return default


def _as_list(value: Any) -> list[Any]:
    """Normaliza ``None``/escalar/sequência para uma lista."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, (str, bytes, Mapping)):
        return [value]
    return [value]


def _mapping_of(value: Any) -> dict[str, Any]:
    """Converte um dicionário ou objeto em ``dict`` plana (para exibição)."""
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "__dict__"):
        return {
            key: item for key, item in vars(value).items() if not key.startswith("_")
        }
    return {}


def _as_float(value: Any, default: float | None = None) -> float | None:
    """Converte para float, aceitando strings com ``%`` e vírgula decimal."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, numbers.Real):
        return float(value)
    if isinstance(value, str):
        text = value.strip().replace("%", "").replace(",", ".")
        if not text:
            return default
        try:
            return float(text)
        except ValueError:
            return default
    return default


def _as_int(value: Any, default: int | None = None) -> int | None:
    """Converte para inteiro, aceitando inteiros, floats e numéricos string."""
    number = _as_float(value)
    if number is None:
        return default
    if not math.isfinite(number):
        return default
    return round(number)


def _to_100(value: Any) -> int | None:
    """Converte uma nota para 0-100, aceitando ``0..1`` ou ``0..100``."""
    number = _as_float(value)
    if number is None or not math.isfinite(number):
        return None
    if 0.0 <= number <= 1.0:
        number *= 100.0
    elif not 0.0 <= number <= 100.0:
        number = max(0.0, min(100.0, number))
    return round(number)


def _fmt(value: Any, fallback: str = ND, digits: int = 1) -> str:
    """Formata um valor para texto, convertendo nulos/infinitos em ``n/d``."""
    if value is None:
        return fallback
    if isinstance(value, bool):
        return "sim" if value else "não"
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            return fallback
        if number.is_integer():
            return str(int(number))
        return f"{number:.{digits}f}".rstrip("0").rstrip(".")
    if isinstance(value, (list, tuple, set, frozenset)):
        parts = [_fmt(item, fallback, digits) for item in value]
        return ", ".join(parts) or fallback
    if isinstance(value, Mapping):
        try:
            return json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(value)
    text = str(value).strip()
    return text or fallback


def _fmt_pct(value: Any, fallback: str = ND, digits: int = 1) -> str:
    """Formata um peso/nota percentual (``0..1`` ou ``0..100``) com ``%``."""
    number = _as_float(value)
    if number is None or not math.isfinite(number):
        return fallback
    if 0.0 <= number <= 1.0:
        number *= 100.0
    text = f"{number:.{digits}f}".rstrip("0").rstrip(".")
    return f"{text}%"


def _cell(value: Any, fallback: str = ND) -> str:
    """Prepara uma célula de tabela: uma linha, sem ``|`` cru e sem ``None``."""
    text = _fmt(value, fallback=fallback)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("|", "\\|")
    text = " ".join(part.strip(" \t") for part in text.split("\n"))
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip() or fallback


def _markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    aligns: Sequence[str] | None = None,
) -> str:
    """Monta uma tabela Markdown alinhada, com separator válido.

    ``aligns`` usa ``---`` (esquerda), ``---:`` (direita) ou ``:---:``
    (centro) por coluna. Linhas com número diferente de colunas são
    normalizadas (preenchimento/truncamento) para não quebrar o Markdown.
    """
    headers = list(headers)
    columns = len(headers)
    aligns = list(aligns) if aligns else ["---"] * columns
    if len(aligns) != columns:
        aligns = (aligns + ["---"] * columns)[:columns]

    head = "| " + " | ".join(_cell(item, fallback="") for item in headers) + " |"
    separator = "| " + " | ".join(f" {item} " for item in aligns) + " |"

    body: list[str] = []
    for row in rows:
        cells = list(row) + [""] * (columns - len(row))
        cells = cells[:columns]
        body.append("| " + " | ".join(_cell(item) for item in cells) + " |")
    return "\n".join([head, separator, *body])


# ---------------------------------------------------------------------------
# Extração de dados de entrada
# ---------------------------------------------------------------------------


def _rule_id(entry: Any) -> str:
    return str(_get_any(entry, ("rule_id", "id", "code", "rule"), "") or "")


def _rule_label(entry: Any) -> str:
    rule_id = _rule_id(entry)
    label = str(_get_any(entry, ("label", "name", "description", "title"), "") or "")
    if not label:
        label = RULE_LABELS.get(rule_id, rule_id or "Regra")
    if rule_id and label != rule_id:
        return f"{rule_id} — {label}"
    return label or rule_id or "Regra"


def _rule_score(entry: Any) -> int | None:
    return _to_100(_get(entry, "score", None))


def _rule_status(entry: Any, score: int | None) -> str:
    declared = _get(entry, "status", None)
    if isinstance(declared, str) and declared.strip():
        return declared.strip().lower()
    if score is None:
        return "n/d"
    if score >= 100:
        return "ok"
    if score >= 50:
        return "atencao"
    return "alerta"


def _rule_items(ats_report: Any) -> list[dict[str, Any]]:
    """Extrai os resultados de regra de ``ATSReport`` de forma tolerante."""
    raw = _get_any(
        ats_report, ("rules", "rule_results", "checklist", "rule_results_list"), ()
    )
    items: list[dict[str, Any]] = []
    for entry in _as_list(raw):
        score = _rule_score(entry)
        found = _get(entry, "found", ()) or ()
        missing = _get(entry, "missing", ()) or ()
        items.append(
            {
                "id": _rule_id(entry),
                "label": _rule_label(entry),
                "score": score,
                "status": _rule_status(entry, score),
                "explanation": _get_any(
                    entry, ("explanation", "detail", "message", "details"), ""
                ),
                "found": ", ".join(_fmt(item) for item in _as_list(found)),
                "missing": ", ".join(_fmt(item) for item in _as_list(missing)),
            }
        )
    return items


def _parser_rows(ats_report: Any) -> list[tuple[str, int | None, str]]:
    """Extrai ``(parser, nota, observação)`` de ``ATSReport``."""
    raw = _get_any(
        ats_report, ("parser_scores", "parser_notes", "scores_by_parser"), None
    )
    rows: list[tuple[str, int | None, str]] = []

    if isinstance(raw, Mapping):
        for name, value in raw.items():
            if isinstance(value, Mapping):
                score = _to_100(
                    _get_any(value, ("score", "note", "value", "result"), None)
                )
                detail = str(
                    _get_any(value, ("detail", "observation", "notes", "obs"), "") or ""
                )
            else:
                score = _to_100(value)
                detail = ""
            rows.append((str(name), score, detail))
    else:
        for entry in _as_list(raw):
            name = str(
                _get_any(entry, ("parser", "name", "profile", "system", "sistema"), "")
                or ""
            )
            score = _to_100(_get_any(entry, ("score", "note", "value", "result"), None))
            detail = str(
                _get_any(entry, ("detail", "observation", "notes", "obs"), "") or ""
            )
            rows.append((name, score, detail))
    return rows


def _criteria_items(match_result: Any) -> list[CriterionResult]:
    """Extrai a abertura por critério de ``MatchResult`` de forma tolerante."""
    raw = _get_any(
        match_result,
        ("criteria", "criteria_breakdown", "breakdown", "criteria_scores"),
        (),
    )
    weights_raw = _get(match_result, "weights", None)
    weights_map: dict[str, float] = {}
    if isinstance(weights_raw, Mapping):
        for name, value in weights_raw.items():
            number = _as_float(value)
            if number is not None:
                weights_map[str(name).casefold()] = number

    items: list[CriterionResult] = []

    def add(
        name: Any,
        weight: Any,
        score: Any,
        detail: Any = "",
    ) -> None:
        name_text = str(name or "").strip()
        if not name_text:
            return
        weight_value = _as_float(weight)
        if weight_value is None:
            weight_value = weights_map.get(name_text.casefold())
        items.append(
            CriterionResult(
                name=name_text,
                weight=weight_value,
                score=_to_100(score) if _as_float(score) is not None else None,
                detail=str(detail or ""),
            )
        )

    if isinstance(raw, Mapping):
        # Aceita {critério: nota} ou {critério: {peso, score, ...}}.
        for name, value in raw.items():
            if isinstance(value, Mapping):
                add(
                    name,
                    _get_any(
                        value,
                        ("weight", "peso", "weight_norm", "normalized_weight"),
                        None,
                    ),
                    _get_any(
                        value,
                        ("score", "note", "value", "normalized_score", "result"),
                        None,
                    ),
                    _get_any(value, ("detail", "explanation", "observation"), ""),
                )
            else:
                add(name, None, value)
    else:
        for entry in _as_list(raw):
            if isinstance(entry, Mapping):
                add(
                    _get_any(entry, ("name", "criterion", "criterio", "key"), ""),
                    _get_any(entry, ("weight", "peso"), None),
                    _get_any(
                        entry,
                        ("score", "note", "value", "normalized_score", "result"),
                        None,
                    ),
                    _get_any(entry, ("detail", "explanation", "observation"), ""),
                )
            elif isinstance(entry, (list, tuple)) and entry:
                name = entry[0]
                weight = entry[1] if len(entry) > 1 else None
                score = entry[2] if len(entry) > 2 else None
                add(name, weight, score)
            elif isinstance(entry, str):
                add(entry, None, None)
            else:
                # Dataclass/objeto (ex.: CriterionResult) com atributos.
                add(
                    _get_any(
                        entry,
                        ("name", "criterion", "criterio", "key"),
                        str(entry),
                    ),
                    _get(entry, "weight", None),
                    _get(entry, "score", None),
                    _get(entry, "detail", ""),
                )
    return items


def _keyword_items(
    raw: Any, weights: Mapping[str, float] | None = None
) -> list[KeywordItem]:
    """Extrai palavras-chave de strings, objetos ou dicionários."""
    items: list[KeywordItem] = []
    for entry in _as_list(raw):
        if isinstance(entry, str):
            keyword = entry
            weight: Any = None
        elif isinstance(entry, Mapping):
            keyword = str(
                _get_any(
                    entry,
                    ("keyword", "term", "text", "value", "name", "palavra"),
                    "",
                )
                or ""
            )
            weight = _get_any(
                entry,
                ("weight", "peso", "importance", "score", "points"),
                None,
            )
        elif isinstance(entry, (list, tuple)) and entry:
            keyword = str(entry[0])
            weight = entry[1] if len(entry) > 1 else None
        else:
            keyword = str(
                _get_any(
                    entry,
                    ("keyword", "term", "text", "value", "name"),
                    str(entry),
                )
                or str(entry)
            )
            weight = _get_any(entry, ("weight", "peso", "importance", "score"), None)

        if not keyword:
            continue
        weight_value = _as_float(weight)
        if weight_value is None and weights and keyword in weights:
            weight_value = weights[keyword]
        if weight_value is None:
            weight_value = 1.0
        items.append(KeywordItem(keyword=keyword, weight=weight_value))
    return items


def _keyword_weights(match_result: Any) -> dict[str, float]:
    raw = _get(match_result, "keyword_weights", None)
    if isinstance(raw, Mapping):
        return {
            str(name): number
            for name, number in ((k, _as_float(v)) for k, v in raw.items())
            if number is not None
        }
    return {}


def _sorted_keywords(items: Sequence[KeywordItem]) -> list[KeywordItem]:
    """Ordena por peso decrescente e, depois, por palavra (ordem estável)."""
    return sorted(items, key=lambda item: (-item.weight, item.keyword.casefold()))


# ---------------------------------------------------------------------------
# Renderização das seções
# ---------------------------------------------------------------------------


def _metadata_block(ats_report: Any) -> list[str]:
    """Bloco de metadados do topo do relatório."""
    resume = _get_any(ats_report, ("resume", "resume_path", "cv", "curriculo"), "")
    job = _get_any(ats_report, ("job", "job_path", "vaga", "vacancy"), "")
    language = _get_any(ats_report, ("language", "lang", "idioma"), "pt")
    generated = _get_any(ats_report, ("generated_at", "generated", "timestamp"), "")
    weights_source = _get_any(ats_report, ("weights_source", "weights_path"), "")
    parsers_source = _get_any(ats_report, ("parsers_source", "parsers_path"), "")

    lines = [
        f"**Currículo:** {_fmt(resume)}  ",
        f"**Vaga:** {_fmt(job)}  ",
        f"**Idioma:** {_fmt(language)}  ",
    ]
    if generated or weights_source or parsers_source:
        extras: list[str] = []
        if generated:
            extras.append(f"**Gerado em:** {_fmt(generated)}")
        if weights_source:
            extras.append(f"**Pesos:** `{_fmt(weights_source)}`")
        if parsers_source:
            extras.append(f"**Parsers:** `{_fmt(parsers_source)}`")
        lines.append("  ".join(extras) + "  ")
    return lines


def _section_summary(ats_report: Any, rules: Sequence[dict[str, Any]]) -> str:
    """Linha de resumo da quantidade de regras e de ``n/d``."""
    total = _as_int(_get(ats_report, "rules_total", None))
    measurable = _as_int(_get(ats_report, "rules_measurable", None))
    if total is None:
        total = len(rules)
    if measurable is None:
        measurable = sum(1 for rule in rules if rule["score"] is not None)
    not_detectable = max(total - measurable, 0)
    return (
        f"**Regras:** {total} avaliadas · {measurable} com nota 0-100 · "
        f"{not_detectable} ``n/d`` (excluídas da média)."
    )


def _section_ats(ats_report: Any) -> list[str]:
    """Seção 1: nota geral ATS e tabela por perfil de parser."""
    overall = _to_100(
        _get_any(
            ats_report,
            ("overall_score", "overall_ats_score", "score", "notes_ats"),
            None,
        )
    )

    rules = _rule_items(ats_report)
    parsers = _parser_rows(ats_report)
    lines = ["## 1. Nota Geral ATS e Tabela por Parser", ""]

    if overall is None:
        lines.append("**Nota Geral ATS: n/d**")
        lines.append("")
        lines.append(
            "A nota geral não pôde ser calculada a partir dos dados disponíveis "
            "(por exemplo, nenhuma regra mensurável foi retornada)."
        )
    else:
        lines.append(f"**Nota Geral ATS: {overall}/100**")
        lines.append("")
        lines.append(
            "Legibilidade e estrutura do currículo extraído, média das regras "
            "mensuráveis (regras ``n/d`` são excluídas do cálculo e não contam "
            "como zero)."
        )
    lines.append("")

    if parsers:
        rows = [
            (
                name,
                score,
                _parser_observation(score, overall),
            )
            for name, score, _detail in parsers
        ]
        lines.append(
            _markdown_table(
                ("Parser", "Nota (0-100)", "Observação"),
                rows,
                ("---", "---:", "---"),
            )
        )
    else:
        lines.append(
            _markdown_table(
                ("Parser", "Nota (0-100)", "Observação"),
                [("(n/d)", None, "Nenhum perfil de parser informado.")],
                ("---", "---:", "---"),
            )
        )
    lines.append("")

    lines.append(_section_summary(ats_report, rules))
    notes = _as_list(_get(ats_report, "notes", ()))
    if notes:
        lines.append("")
        for note in notes:
            lines.append(f"- {_fmt(note)}")
    lines.append("")
    return lines


def _parser_observation(score: int | None, overall: int | None) -> str:
    """Descreve a diferença de um parser em relação à nota geral."""
    if score is None or overall is None:
        return "Nota indisponível."
    difference = int(score) - int(overall)
    if difference == 0:
        return "Igual à nota geral."
    if difference > 0:
        noun = "ponto" if difference == 1 else "pontos"
        return f"{difference} {noun} acima da nota geral."
    noun = "ponto" if abs(difference) == 1 else "pontos"
    return f"{-difference} {noun} abaixo da nota geral."


def _section_rules(ats_report: Any) -> list[str]:
    """Seção 2: checklist de regras com nota e explicação."""
    rules = _rule_items(ats_report)
    lines = ["## 2. Checklist de Regras", ""]

    if not rules:
        lines.append(
            "Nenhuma regra foi avaliada; o checklist ficou indisponível (n/d)."
        )
        lines.append("")
        return lines

    rows = [
        (
            index,
            rule["label"],
            rule["status"],
            rule["score"] if rule["score"] is not None else ND,
            rule["explanation"] or ND,
        )
        for index, rule in enumerate(rules, start=1)
    ]
    lines.append(
        _markdown_table(
            ("#", "Regra", "Status", "Nota (0-100)", "Explicação"),
            rows,
            ("---:", "---", "---", "---:", "---"),
        )
    )
    lines.append("")
    lines.append(
        "**Legenda:** ``ok`` (100) · ``atencao`` (50-99) · ``alerta`` "
        "(1-49 ou 0) · ``n/d`` (não mensurável pelo texto puro)."
    )
    lines.append("")
    return lines


def _section_transparency() -> list[str]:
    """Seção 3: nota obrigatória de transparência sobre estimativas ATS."""
    return [
        "## 3. Nota de Transparência",
        "",
        f"> {_TRANSPARENCY_PARAGRAPH}",
        "",
        (
            "- As notas por parser usam a mesma base de regras documentadas, com "
            "pesos diferentes por perfil (Workday, Greenhouse, Taleo, Lever, iCIMS, "
            "Resume Matcher e open-resume)."
        ),
        (
            "- ``n/d`` significa que a regra não pode ser avaliada com o texto puro "
            "extraído; isso não é uma nota zero e não exclui a regra da média por "
            "ser um erro."
        ),
        (
            "- O Score da Vaga depende dos pesos de ``config/weights.yaml`` e das "
            "informações disponíveis em texto. Metadados não informados ficam "
            "neutros ou são redistribuídos entre os critérios ativos."
        ),
        (
            "- O relatório é gerado localmente e não envia dados pessoais para "
            "terceiros."
        ),
        "",
    ]


def _section_score(ats_report: Any, match_result: Any) -> list[str]:
    """Seção 4: Score da Vaga com abertura por critério."""
    lines = ["## 4. Score da Vaga — Abertura por Critério", ""]
    if match_result is None:
        lines.append(
            "**Score da Vaga: n/d** — o motor de aderência não foi executado "
            "ou não retornou resultado."
        )
        lines.append("")
        return lines

    total = _to_100(
        _get_any(
            match_result,
            ("total_score", "score", "match_score", "overall_score"),
            None,
        )
    )
    criteria = _criteria_items(match_result)

    if total is None and all(item.points is not None for item in criteria):
        total = sum(item.points for item in criteria)

    if total is None:
        lines.append("**Score da Vaga: n/d**")
        lines.append("")
        lines.append(
            "O score total não pôde ser calculado a partir dos dados disponíveis."
        )
    else:
        lines.append(f"**Score da Vaga: {total}/100**")
        lines.append("")
        lines.append(
            "Abertura do score pela régua de pesos: cada critério contribui "
            "com ``peso × nota``; a soma das contribuições (quando todos os "
            "pesos e notas estão disponíveis) equivale ao total."
        )
    lines.append("")

    if criteria:
        rows = []
        for item in criteria:
            score_100 = item.score_100
            rows.append(
                (
                    CRITERIA_LABELS.get(item.name, item.name),
                    _fmt_pct(item.weight),
                    _fmt(score_100) if score_100 is not None else ND,
                    score_100 if score_100 is not None else ND,
                    _fmt(item.points) if item.points is not None else ND,
                    _fmt(item.detail) if item.detail else "",
                )
            )
        lines.append(
            _markdown_table(
                (
                    "Critério",
                    "Peso",
                    "Nota (0-1)",
                    "Nota (0-100)",
                    "Contribuição",
                    "Detalhe",
                ),
                rows,
                ("---", "---:", "---:", "---:", "---:", "---"),
            )
        )
        lines.append("")

        redistributed = _as_list(_get(match_result, "redistributed_criteria", ()))
        if redistributed:
            lines.append(
                "**Critérios redistribuídos:** "
                + ", ".join(_fmt(item) for item in redistributed)
                + ". Os pesos ativos foram renormalizados para somar 100%."
            )
            lines.append("")
    else:
        lines.append(
            "Abertura por critério indisponível (n/d): o motor de aderência "
            "não retornou os critérios da régua."
        )
        lines.append("")

    notes = _as_list(_get(match_result, "notes", ()))
    if notes:
        lines.append("**Observações:**")
        lines.append("")
        for note in notes:
            lines.append(f"- {_fmt(note)}")
        lines.append("")
    return lines


def _section_keywords(match_result: Any) -> list[str]:
    """Seção 5: palavras-chave encontradas vs. ausentes, ordenadas por peso."""
    lines = ["## 5. Palavras-chave: Encontradas vs. Ausentes", ""]
    if match_result is None:
        lines.append("n/d — o motor de aderência não retornou palavras-chave.")
        lines.append("")
        return lines

    weights = _keyword_weights(match_result)
    matched = _sorted_keywords(
        _keyword_items(_get(match_result, "matched_keywords", ()), weights)
    )
    missing = _sorted_keywords(
        _keyword_items(_get(match_result, "missing_keywords", ()), weights)
    )

    lines.append(
        f"**Resumo:** {len(matched)} encontradas · {len(missing)} ausentes "
        "(listas ordenadas por peso, do maior para o menor)."
    )
    lines.append("")

    def _keyword_table(
        title: str, items: Sequence[KeywordItem], empty: str
    ) -> list[str]:
        block = [f"### {title}", ""]
        if not items:
            block.append(empty)
            block.append("")
            return block
        block.append(
            _markdown_table(
                ("#", "Palavra-chave", "Peso"),
                [
                    (index, item.keyword, _fmt(item.weight))
                    for index, item in enumerate(items, start=1)
                ],
                ("---:", "---", "---:"),
            )
        )
        block.append("")
        return block

    lines.extend(
        _keyword_table(
            "Encontradas", matched, "Nenhuma palavra-chave encontrada foi registrada."
        )
    )
    lines.extend(
        _keyword_table(
            "Ausentes (ordenadas por peso)",
            missing,
            "Nenhuma palavra-chave ausente foi registrada.",
        )
    )
    return lines


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------


def render_markdown_report(
    ats_report: ATSReport,
    match_result: MatchResult,
) -> str:
    """Renderiza o relatório completo em Markdown.

    Args:
        ats_report: resultados de ``rules_engine.py`` (nota geral, notas por
            parser e checklist de regras). Aceita o contrato de
            :class:`ATSReport` ou objetos/dicionários equivalentes.
        match_result: resultados de ``matcher.py`` (score, critérios e
            palavras-chave). Aceita o contrato de :class:`MatchResult` ou
            objetos/dicionários equivalentes.

    Returns:
        Texto UTF-8 em Markdown, terminado em quebra de linha. Campos nulos
        são exibidos como ``n/d``; nenhum ``None`` aparece cru no arquivo.
    """
    _rule_items(ats_report)
    blocks: list[list[str]] = [
        ["# Relatório ATS-Check", ""],
        _metadata_block(ats_report),
        "",
        [
            (
                "> **Transparência:** as notas por parser (Workday, Greenhouse, etc.) "
                "são **estimativas** baseadas em regras documentadas e **não garantem "
                "aprovação** no ATS real. Detalhes na seção 3."
            )
        ],
        "",
        _section_ats(ats_report),
        _section_rules(ats_report),
        _section_transparency(),
        _section_score(ats_report, match_result),
        _section_keywords(match_result),
    ]

    blocks.append(
        [
            "---",
            "",
            "_ATS-Check · relatório local, sem envio de dados para terceiros._",
            "",
        ]
    )

    lines: list[str] = []
    for block in blocks:
        if not block:
            continue
        if lines and lines[-1] != "":
            lines.append("")
        lines.extend(block)

    return "\n".join(lines).strip("\n") + "\n"


def write_markdown_report(
    ats_report: ATSReport,
    match_result: MatchResult,
    out_path: str | Path,
) -> Path:
    """Grava o relatório Markdown em ``out_path``, criando os diretórios pais.

    Args:
        ats_report, match_result: mesmos parâmetros de
            :func:`render_markdown_report`.
        out_path: caminho do arquivo ``.md`` (diretórios pais são criados).

    Returns:
        O caminho efetivamente gravado (:class:`pathlib.Path`).
    """
    path = Path(out_path)
    report = ats_report
    if not _get(report, "generated_at", ""):
        try:
            report = replace(
                report,
                generated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
            )
        except (TypeError, ValueError):
            report = ats_report

    content = render_markdown_report(report, match_result)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


def _json_ats_report(ats_report: Any) -> dict[str, Any]:
    """Serializa a parte de parsing ATS do relatório JSON."""
    rules = _rule_items(ats_report)
    parsers = {name: score for name, score, _detail in _parser_rows(ats_report)}
    return {
        "overall_score": _to_100(
            _get_any(
                ats_report,
                ("overall_score", "overall_ats_score", "score", "notes_ats"),
                None,
            )
        ),
        "parser_scores": parsers,
        "rules": rules,
        "rules_total": _get(ats_report, "rules_total", len(rules)),
        "rules_measurable": _get(ats_report, "rules_measurable", None),
        "notes": _as_list(_get(ats_report, "notes", ())),
        "resume": _get(ats_report, "resume", None),
        "job": _get(ats_report, "job", None),
        "language": _get(ats_report, "language", None),
        "generated_at": _get(ats_report, "generated_at", None),
        "weights_source": _get(ats_report, "weights_source", None),
        "parsers_source": _get(ats_report, "parsers_source", None),
    }


def _json_match_result(match_result: Any) -> dict[str, Any]:
    """Serializa a abertura por critério do relatório JSON."""
    return {
        "total_score": _to_100(_get_any(match_result, ("total_score", "score"), None)),
        "criteria": [
            {
                "name": item.name,
                "weight": item.weight,
                "score": item.score,
                "detail": item.detail,
            }
            for item in _criteria_items(match_result)
        ],
        "redistributed_criteria": _as_list(
            _get(match_result, "redistributed_criteria", ())
        ),
        "notes": _as_list(_get(match_result, "notes", ())),
    }


def _json_keywords(match_result: Any) -> dict[str, Any]:
    """Serializa as palavras-chave encontradas/ausentes (por peso)."""
    weights = _keyword_weights(match_result)
    matched = _sorted_keywords(
        _keyword_items(_get(match_result, "matched_keywords", ()), weights)
    )
    missing = _sorted_keywords(
        _keyword_items(_get(match_result, "missing_keywords", ()), weights)
    )
    return {
        "matched": [item.keyword for item in matched],
        "missing": [item.keyword for item in missing],
        "matched_weighted": [
            {"keyword": item.keyword, "weight": item.weight} for item in matched
        ],
        "missing_weighted": [
            {"keyword": item.keyword, "weight": item.weight} for item in missing
        ],
    }


def render_json_report(
    ats_report: Any,
    match_result: Any,
) -> str:
    """Renderiza o relatório completo em JSON (versão de schema ``1.0``).

    Args:
        ats_report, match_result: mesmos parâmetros de
            :func:`render_markdown_report`.

    Returns:
        Texto UTF-8 em JSON, terminado em quebra de linha. Campos nulos
        são serializados como ``null``; nenhum ``None`` cru aparece.
    """
    data: dict[str, Any] = {
        "schema_version": "1.0",
        "ats_parsing": _json_ats_report(ats_report),
        "job_match": _json_match_result(match_result),
        "keywords": _json_keywords(match_result),
        "transparency_note": (
            "As notas por parser (Workday, Greenhouse, etc.) são estimativas "
            "baseadas em regras documentadas e não garantem aprovação no ATS real."
        ),
    }
    return json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n"


def write_json_report(
    ats_report: Any,
    match_result: Any,
    out_path: str | Path,
) -> Path:
    """Grava o relatório JSON em ``out_path``, criando os diretórios pais.

    Args:
        ats_report, match_result: mesmos parâmetros de
            :func:`render_json_report`.
        out_path: caminho do arquivo ``.json`` (diretórios pais são criados).

    Returns:
        O caminho efetivamente gravado (:class:`pathlib.Path`).
    """
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_json_report(ats_report, match_result),
        encoding="utf-8",
        newline="\n",
    )
    return path


def render_terminal_summary(
    ats_report: Any,
    match_result: Any,
    output_path: str | Path | None = None,
) -> str:
    """Renderiza um resumo executivo em texto simples, no terminal.

    O resumo é curto (bem menos de 20 linhas), não usa ANSI e é seguro para
    pipes/redirecionamento. Ele mostra a nota geral ATS, o score de
    compatibilidade, os alertas críticos (se houver) e as palavras-chave
    ausentes mais pesadas, além do caminho do relatório completo.

    Args:
        ats_report, match_result: mesmos parâmetros das seções de ATS e do
            score.
        output_path: caminho do relatório completo gravado, quando houver.

    Returns:
        Texto em linhas simples, terminado em quebra de linha.
    """
    overall = _to_100(
        _get_any(
            ats_report,
            ("overall_score", "overall_ats_score", "score", "notes_ats"),
            None,
        )
    )
    total = _to_100(_get_any(match_result, ("total_score", "score"), None))
    lines = ["ATS-Check — resumo", ""]
    lines.append(f"Nota Geral ATS: {overall if overall is not None else ND}/100")
    lines.append(f"Score de Compatibilidade: {total if total is not None else ND}/100")

    rules = _rule_items(ats_report)
    critical = [rule for rule in rules if rule["status"] == "alerta"]
    lines.append("")
    if critical:
        lines.append("Alertas críticos:")
        for rule in critical[:3]:
            score = rule["score"] if rule["score"] is not None else ND
            lines.append(
                f"  - {rule['label']}: {score}/100 — {rule['explanation'] or ''}"
            )
        if len(critical) > 3:
            lines.append(f"  ... e mais {len(critical) - 3}.")
    else:
        lines.append("Alertas críticos: nenhum")

    weights = _keyword_weights(match_result)
    missing = _sorted_keywords(
        _keyword_items(_get(match_result, "missing_keywords", ()), weights)
    )
    lines.append("")
    if missing:
        top = ", ".join(item.keyword for item in missing[:5])
        lines.append(f"Palavras-chave ausentes (top 5): {top}")
    else:
        lines.append("Palavras-chave ausentes: nenhuma")

    lines.append("")
    if output_path is not None:
        lines.append(f"Relatório completo: {output_path}")
    else:
        lines.append("Relatório completo: n/a (stdout)")
    return "\n".join(lines) + "\n"

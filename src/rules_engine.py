"""Regras objetivas de legibilidade para o ATS-Check.

Este módulo avalia checagens que podem ser feitas apenas com o texto
normalizado extraído de um currículo, sem depender de metadados do parser.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - apenas tipagem estática
    from .parser import ParsedDocument
    from .report import ATSReport

try:  # import como pacote (``src.rules_engine``)
    from .config_loader import RULE_ORDER, ParserProfile, ParsersConfig
    from .report import ATSReport
except ImportError:  # import direto (os testes inserem ``src/`` no sys.path)
    from config_loader import RULE_ORDER, ParserProfile, ParsersConfig
    from report import ATSReport

__all__ = [
    "DEFAULT_MIN_CHARS",
    "DEFAULT_REFERENCE_CHARS",
    "ParserProfile",
    "ParsersConfig",
    "RuleResult",
    "calculate_overall_score",
    "calculate_parser_scores",
    "canonical_rule_id",
    "check_contact_in_body",
    "check_date_consistency",
    "check_no_tables_or_textboxes",
    "check_single_column",
    "check_standard_headings",
    "check_text_yield",
    "evaluate_ats_rules",
]

#: Abaixo disso o texto é considerado insuficiente (nota 0), alinhado ao
#: alerta crítico usado para PDFs em imagem.
DEFAULT_MIN_CHARS = 100

#: Volume a partir do qual o texto é considerado adequado (nota 100).
DEFAULT_REFERENCE_CHARS = 500


@dataclass(frozen=True)
class RuleResult:
    """Resultado de uma regra estrutural.

    Atributos:
        rule_id: identificador estável da regra (ex.: ``check_text_yield``).
        label: rótulo exibido no checklist do relatório.
        score: nota de 0 a 100, ou ``None`` para ``n/d`` (não mensurável
            a partir do texto puro).
        explanation: explicação em português com o dado que sustenta a nota.
        found: seções encontradas (por rótulo), quando a regra as reporta.
        missing: seções ausentes (por rótulo), quando a regra as reporta.
    """

    rule_id: str
    label: str
    score: int | None
    explanation: str
    found: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        """Alias curto para ``rule_id``."""
        return self.rule_id

    @property
    def status(self) -> str:
        """Estado legível para o checklist: ``ok``, ``atencao``, ``alerta`` ou ``n/d``.

        A faixa é: 100 = ``ok``; 50-99 = ``atencao``; 1-49 = ``alerta``;
        0 = ``alerta``; ``None`` = ``n/d``.
        """
        if self.score is None:
            return "n/d"
        if self.score >= 100:
            return "ok"
        if self.score >= 50:
            return "atencao"
        return "alerta"


def _count_useful_characters(text: str) -> int:
    """Conta caracteres que carregam conteúdo, ignorando espaços e controles.

    Espaços, tabs, quebras de linha e caracteres de controle não ajudam a
    avaliar legibilidade, então não entram na contagem.
    """
    return sum(1 for ch in text if ch.isprintable() and not ch.isspace())


def check_text_yield(
    text: str,
    reference_chars: int = DEFAULT_REFERENCE_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> RuleResult:
    """Avalia o volume de texto útil extraído de um currículo.

    A nota é 0 abaixo de ``min_chars``; entre ``min_chars`` e
    ``reference_chars`` a escala é linear (inteiro, truncado); a partir de
    ``reference_chars`` a nota é 100. Se os dois limiares forem iguais, a
    regra se comporta como um limiar binário (100 em ``>= min_chars``).

    Args:
        text: texto normalizado extraído do currículo.
        reference_chars: limiar de volume recomendado (padrão: 500).
        min_chars: limiar mínimo abaixo do qual a nota é 0 (padrão: 100).

    Returns:
        :class:`RuleResult` com a nota, o rótulo e uma explicação que inclui
        a contagem exata de caracteres úteis.
    """
    if min_chars < 0:
        raise ValueError("min_chars deve ser maior ou igual a zero")
    if reference_chars < min_chars:
        raise ValueError("reference_chars deve ser maior ou igual a min_chars")

    useful = _count_useful_characters(text)

    if useful < min_chars:
        score = 0
        explanation = (
            f"alerta crítico: {useful} caracteres úteis extraídos, abaixo do "
            f"limiar mínimo de {min_chars} (alinhado ao caso de PDF em "
            f"imagem); nota 0."
        )
    elif useful >= reference_chars:
        score = 100
        explanation = (
            f"{useful} caracteres úteis extraídos, no ou acima do limiar "
            f"recomendado de {reference_chars}; volume adequado — nota 100."
        )
    else:
        score = ((useful - min_chars) * 100) // (reference_chars - min_chars)
        severity = "alerta" if score < 50 else "atenção"
        explanation = (
            f"{severity}: {useful} caracteres úteis extraídos, abaixo do "
            f"limiar recomendado de {reference_chars}; nota {score} na escala "
            f"linear de {min_chars} a {reference_chars} caracteres."
        )

    return RuleResult(
        rule_id="check_text_yield",
        label="Rende texto",
        score=score,
        explanation=explanation,
    )


# ---------------------------------------------------------------------------
# F3.2 — Heurísticas de layout: coluna única e ausência de tabelas/caixas
# ---------------------------------------------------------------------------
#
# Política de honestidade técnica:
#   * ``check_single_column`` só atribui nota quando existe evidência
#     determinística (metadado de colunas ou 3+ linhas com dois blocos de
#     texto substantialmente preenchidos). Sem isso, retorna ``score=None``
#     (``n/d``): texto puro não traz coordenadas, e ausência de sinais não
#     prova layout de uma coluna.
#   * ``check_no_tables_or_textboxes`` penaliza evidências observáveis
#     (tabelas no metadado DOCX, pipes, tabulações e blocos de 4+ espaços).
#     Ausência de evidências nesses sinais rende 100, com aviso de que PDF
#     pode ter tabelas/caixas invisíveis ao texto extraído.
#
# As regras usam ``raw_text`` (não ``normalized_text``) porque tabs e blocos
# de espaços são exatamente os sinais de layout que a normalização apaga.

#: Linhas com dois blocos de texto necessárias para tratar o layout como
#: múlti-coluna com evidência forte (duas podem ser alinhamento de contato).
MIN_COLUMN_EVIDENCE_LINES = 3

#: Bloco mínimo (palavras/caracteres) para contar como conteúdo, e não como
#: rótulo curto de cabeçalho ou linha de contato.
MIN_CLUSTER_WORDS = 2
MIN_CLUSTER_CHARS = 12

#: Penalidades da regra de coluna única.
PENALTY_PER_COLUMN_LINE = 20
MULTI_COLUMN_FLOOR = 10

#: Penalidades da regra de tabelas/caixas de texto.
PENALTY_PER_TABLE = 20
MAX_TABLE_PENALTY = 60
PENALTY_PER_TEXTBOX = 20
MAX_TEXTBOX_PENALTY = 40
PENALTY_PER_TAB_LINE = 10
MAX_TAB_PENALTY = 30
PENALTY_PER_PIPE_LINE = 15
MAX_PIPE_PENALTY = 45
PENALTY_PER_SPACE_LINE = 15
MAX_SPACE_PENALTY = 40
PENALTY_PER_WEAK_SPACE_LINE = 5
MAX_WEAK_SPACE_PENALTY = 15

#: Chaves de metadado aceitas para contagem de colunas e de tabelas/caixas.
_COLUMN_COUNT_KEYS = (
    "column_count",
    "layout_columns",
    "num_columns",
    "columns",
    "text_columns",
)
_TABLE_COUNT_KEYS = ("table_count", "docx_table_count", "tables_count")
_TEXTBOX_COUNT_KEYS = ("textbox_count", "text_box_count", "text_boxes_count")

_LAYOUT_SINGLE_VALUES = {
    "single",
    "single_column",
    "one_column",
    "coluna_unica",
    "uma_coluna",
    "1",
}
_LAYOUT_MULTI_VALUES = {
    "multi",
    "multi_column",
    "multiple_columns",
    "dupla_coluna",
    "duas_colunas",
    "2_colunas",
    "2",
}

# Uma tabulação isolada também separa colunas (é sinal de layout mais
# forte que espaços); espaços exigem 4+ para não quebrar linhas de prosa.
_GAP_RE = re.compile(r"[ \t]{4,}|\t+")
_PIPE_RE = re.compile(r"\|")


def _metadata_map(doc: ParsedDocument) -> dict[str, Any]:
    """Retorna o metadata do documento como dict (ou {} se ausente/inválido)."""
    metadata = getattr(doc, "metadata", None)
    return metadata if isinstance(metadata, dict) else {}


def _metadata_int_key(
    doc: ParsedDocument, keys: Sequence[str]
) -> tuple[int | None, str | None, bool]:
    """Lê o primeiro valor inteiro entre ``keys``, informando a chave usada.

    Returns:
        ``(valor, chave, True)`` quando alguma chave existe (valor pode ser
        ``None`` se existir mas for nulo/inválido); ``(None, None, False)``
        quando nenhuma chave existe.
    """
    metadata = _metadata_map(doc)
    for key in keys:
        if key not in metadata:
            continue
        value = metadata[key]
        if isinstance(value, bool):
            return None, key, True
        if isinstance(value, int):
            return value, key, True
        if isinstance(value, float) and value.is_integer():
            return int(value), key, True
        if isinstance(value, str):
            match = re.fullmatch(r"\s*-?\d+\s*", value)
            if match:
                return int(value), key, True
        return None, key, True
    return None, None, False


def _metadata_int(doc: ParsedDocument, keys: Sequence[str]) -> tuple[int | None, bool]:
    """Lê o primeiro valor inteiro entre ``keys``.

    Returns:
        ``(valor, True)`` quando alguma chave existe (valor pode ser ``None``
        se existir mas for nulo/inválido); ``(None, False)`` quando nenhuma
        chave existe.
    """
    value, _key, found = _metadata_int_key(doc, keys)
    return value, found


def _metadata_bool(
    doc: ParsedDocument, keys: Sequence[str]
) -> tuple[bool | None, bool]:
    """Lê um booleano entre ``keys``, aceitando "true"/"false" em texto."""
    metadata = _metadata_map(doc)
    for key in keys:
        if key not in metadata:
            continue
        value = metadata[key]
        if isinstance(value, bool):
            return value, True
        if isinstance(value, str):
            normalized = value.strip().casefold()
            if normalized in {"true", "1", "yes", "sim"}:
                return True, True
            if normalized in {"false", "0", "no", "não"}:
                return False, True
        return None, True
    return None, False


def _column_count(doc: ParsedDocument) -> tuple[int | None, bool]:
    """Descobre a coluna única a partir de metadados, quando houver.

    Returns:
        ``(colunas, True)`` para metadado válido; ``(None, True)`` para
        metadado presente mas inválido; ``(None, False)`` quando não há
        metadado de colunas (aí a análise heurística de texto se aplica).
    """
    metadata = _metadata_map(doc)
    found_invalid = False

    for key in _COLUMN_COUNT_KEYS:
        if key not in metadata:
            continue
        value, found = _metadata_int(doc, (key,))
        if not found:
            return None, False
        if value is not None and value > 0:
            # Uma chave válida prevalece sobre outra inconsistente.
            return value, True
        # 0, negativo, nulo ou não numérico: metadado inconsistente. Pode
        # haver outra chave confiável no mesmo metadata, então segue a leitura.
        found_invalid = True

    layout = (
        metadata.get("layout")
        or metadata.get("layout_mode")
        or metadata.get("page_layout")
    )
    if isinstance(layout, str):
        normalized = re.sub(r"[\s\-]+", "_", layout.strip().casefold())
        if normalized in _LAYOUT_SINGLE_VALUES:
            return 1, True
        if normalized in _LAYOUT_MULTI_VALUES:
            return 2, True
        found_invalid = True

    if found_invalid:
        return None, True
    return None, False


def _clusters(line: str) -> list[str]:
    """Separa uma linha em blocos por 4+ espaços ou tabs."""
    return [part.strip() for part in _GAP_RE.split(line) if part.strip()]


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _is_content_cluster(text: str) -> bool:
    """Bloco grande o suficiente para ser conteúdo, não um rótulo curto."""
    return _word_count(text) >= MIN_CLUSTER_WORDS and len(text) >= MIN_CLUSTER_CHARS


def _is_layout_cluster(text: str) -> bool:
    """Bloco com conteúdo mínimo para compor uma coluna de layout.

    Mais permissivo que :func:`_is_content_cluster`: um rótulo curto do lado
    esquerdo (``"Kubernetes"``, ``"Terraform"``) também é conteúdo de coluna
    quando o outro lado traz texto substantivo. Sem isso, layouts reais com
    rótulos de uma palavra nunca seriam detectados.
    """
    return _word_count(text) >= 1 and len(text) >= 4


def _has_substantial_cluster(text: str) -> bool:
    """Há ao menos um bloco com conteúdo substantivo na linha."""
    return _is_content_cluster(text)


def _has_alphanumeric(text: str) -> bool:
    return any(char.isalnum() for char in text)


def _has_table_content(line: str) -> bool:
    """True quando os pipes separam segmentos com conteúdo (não só ``---``)."""
    segments = [segment.strip() for segment in _PIPE_RE.split(line) if segment.strip()]
    return len(segments) >= 2 and any(
        _has_alphanumeric(segment) for segment in segments
    )


def _two_column_lines(doc: ParsedDocument) -> list[tuple[int, str]]:
    """Linhas com dois ou mais blocos de texto substantialmente preenchidos.

    Cada bloco precisa de ao menos 2 palavras e 15 caracteres para evitar
    falsos positivos em linhas de contato (``Nome: João  Tel: ...``) e em
    cabeçalhos curtos. A linha original (com tabs/espaços) é preservada.
    """
    found: list[tuple[int, str]] = []
    for number, line in enumerate(
        (getattr(doc, "raw_text", "") or "").splitlines(), start=1
    ):
        if not line.strip():
            continue
        clusters = _clusters(line)
        if (
            len(clusters) >= 2
            and all(_is_layout_cluster(cluster) for cluster in clusters)
            and any(_has_substantial_cluster(cluster) for cluster in clusters)
        ):
            found.append((number, line))
    return found


def _classify_layout_lines(
    raw_text: str,
) -> tuple[
    list[tuple[int, str]],
    list[tuple[int, str]],
    list[tuple[int, str]],
    list[tuple[int, str]],
]:
    """Classifica linhas por tipo de evidência visual (uma categoria por linha).

    Ordem de precedência: pipes > tabulação > espaços > espaços fracos. Isso
    evita penalizar duas vezes a mesma linha quando ela tem tabs e espaços.
    """
    pipes: list[tuple[int, str]] = []
    tabs: list[tuple[int, str]] = []
    spaces: list[tuple[int, str]] = []
    weak_spaces: list[tuple[int, str]] = []

    for number, line in enumerate((raw_text or "").splitlines(), start=1):
        if not line.strip():
            continue

        if line.count("|") >= 2 and _has_table_content(line):
            pipes.append((number, line))
            continue

        if "\t" in line and len(_clusters(line)) >= 2:
            tabs.append((number, line))
            continue

        clusters = _clusters(line)
        layout_clusters = [
            cluster for cluster in clusters if _is_layout_cluster(cluster)
        ]
        if (
            len(clusters) >= 2
            and len(layout_clusters) >= 2
            and any(_has_substantial_cluster(cluster) for cluster in layout_clusters)
        ):
            spaces.append((number, line))
        elif len(clusters) >= 3:
            weak_spaces.append((number, line))

    return pipes, tabs, spaces, weak_spaces


def _clamp(value: int) -> int:
    """Limita uma nota ao intervalo 0-100.

    As penalidades das regras de layout são subtraídas de 100; sem esse
    limite, documentos com muita evidência poderiam produzir notas negativas
    (fora do contrato 0-100 dos ``RuleResult``).
    """
    return max(0, min(100, value))


def _truncate(text: str, limit: int = 140) -> str:
    """Compacta e trunca evidências para não explode a explicação."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1] + "…"


def _format_evidence(entries: Sequence[tuple[int, str]], limit: int = 3) -> str:
    """Formula ``(número da linha, texto)`` como lista legível."""
    shown = list(entries)[:limit]
    parts = [f"linha {number}: {_truncate(line)}" for number, line in shown]
    remaining = len(entries) - len(shown)
    if remaining > 0:
        parts.append(f"... e mais {remaining} linha(s)")
    return "; ".join(parts)


def _result(
    rule_id: str, label: str, score: int | None, explanation: str
) -> RuleResult:
    """Constrói um RuleResult (aceitando ``None`` para ``n/d``)."""
    return RuleResult(
        rule_id=rule_id,
        label=label,
        score=score,
        explanation=explanation,
    )


def _not_detectable(rule_id: str, label: str, explanation: str) -> RuleResult:
    """Resultado ``n/d`` com explicação de limitação técnica."""
    return _result(rule_id, label, None, explanation)


def check_single_column(doc: ParsedDocument) -> RuleResult:
    """Verifica indícios de múltiplas colunas usando texto e metadados.

    A regra só devolve nota ``0-100`` com evidência determinística:

    * metadado de colunas (``column_count``, ``layout_columns``,
      ``num_columns``, ``columns`` ou ``layout`` reconhecido) — usado como
      fonte autoritativa; ou
    * 3+ linhas com dois ou mais blocos de texto substantialmente preenchidos
      separados por 4+ espaços/tabs — indício forte de layout múltiplo.

    Caso contrário, retorna ``score=None`` (``n/d``) explicando que a
    checagem por texto puro não garante layout de coluna única. Regras
    ``n/d`` devem ser excluídas do denominador da média (F3.6).

    Args:
        doc: documento extraído (``raw_text`` e ``metadata``).

    Returns:
        :class:`RuleResult` com nota, status (``ok``/``atencao``/``alerta``/
        ``n/d``) e explicação que distingue evidência positiva de limitação.
    """
    rule_id = "uma_coluna_so"
    label = "Uma coluna só (layout)"
    raw_text = getattr(doc, "raw_text", "") or ""

    if not raw_text.strip():
        return _not_detectable(
            rule_id,
            label,
            "Texto extraído vazio: não é possível avaliar o layout de colunas. "
            "n/d — excluída da média por não ser mensurável.",
        )

    columns, found = _column_count(doc)
    if found:
        if columns == 1:
            return _result(
                rule_id,
                label,
                100,
                "Metadado de extração indica 1 coluna (layout de coluna única). "
                "Nota 100 com base em evidência positiva do metadado.",
            )
        if columns is not None and columns > 1:
            penalty = 30 * (columns - 1)
            score = _clamp(100 - penalty)
            return _result(
                rule_id,
                label,
                score,
                f"Metadado de extração indica {columns} colunas; penalidade "
                f"proporcional de -{penalty} pts. Nota {score}.",
            )
        return _not_detectable(
            rule_id,
            label,
            "Metadado de colunas presente, porém inválido "
            "(um dos valores numéricos é zero, negativo ou nulo): "
            "não é possível confirmar o layout. n/d — excluída da média por "
            "não ser mensurável.",
        )

    column_lines = _two_column_lines(doc)
    if len(column_lines) >= MIN_COLUMN_EVIDENCE_LINES:
        penalty = PENALTY_PER_COLUMN_LINE * len(column_lines)
        score = max(MULTI_COLUMN_FLOOR, _clamp(100 - penalty))
        return _result(
            rule_id,
            label,
            score,
            f"Evidência positiva de múltiplas colunas: {len(column_lines)} "
            f"linhas com dois ou mais blocos de texto substantialmente "
            f"preenchedidos separados por 4+ espaços ou tabs. Penalidade "
            f"proporcional (-{penalty} pts), nota {score}. Evidências: "
            f"{_format_evidence(column_lines, limit=3)}",
        )

    if column_lines:
        return _not_detectable(
            rule_id,
            label,
            f"Sinais fracos de múltiplas colunas ({len(column_lines)} linha(s) "
            f"com dois blocos de texto), mas insuficientes para conclusão: a "
            f"checagem por texto puro não garante layout de coluna única. "
            f"Evidências: {_format_evidence(column_lines, limit=2)} "
            "n/d — excluída da média por não ser mensurável.",
        )

    return _not_detectable(
        rule_id,
        label,
        "Não é possível confirmar coluna única por texto puro (limitação "
        "técnica): o texto extraído não traz coordenadas de caractere nem "
        "metadado de layout, e a ausência de sinais de múltiplas colunas não "
        "prova que o documento tem uma coluna só. A checagem por texto puro "
        "não garante layout de coluna única; seria necessária análise por "
        "coordenadas (ex.: pdfplumber) ou metadado de layout. "
        "n/d — excluída da média por não ser mensurável.",
    )


def check_no_tables_or_textboxes(doc: ParsedDocument) -> RuleResult:
    """Penaliza tabelas e caixas de texto indicadas por metadado ou texto.

    Evidências consideradas:

    * ``table_count``/``docx_table_count``/``tables_count`` no metadata (DOCX);
    * ``textbox_count``/``text_box_count``/``text_boxes_count`` ou
      ``has_textboxes``;
    * linhas com 2+ pipes separando conteúdo (tabelas/markdown);
    * linhas com tabulação entre blocos;
    * linhas com colunas separadas por 4+ espaços (blocos com conteúdo);
    * linha com 3+ blocos curtos (indício fraco, penalidade menor).

    Penalidades são proporcionais e limitadas; o total fica em 0-100. A
    evidência de texto (pipes, tabulações, blocos de espaços) é sempre
    avaliada, inclusive em DOCX. Só quando o documento é DOCX, não há
    ``table_count`` nem ``textbox_count`` e o texto não traz nenhum sinal a
    regra retorna ``n/d``: sem metadado nem evidência observável, a ausência
    de tabelas não é demonstrável. Em PDF, ausência de evidências nos sinais
    de texto rende 100 com aviso de que tabelas desenhadas/caixas podem não
    aparecer no texto extraído.

    Args:
        doc: documento extraído (``raw_text`` e ``metadata``).

    Returns:
        :class:`RuleResult` com nota e explicação listando cada evidência e
        seus pontos.
    """
    rule_id = "sem_tabela_caixa_texto"
    label = "Sem tabela ou caixa de texto"
    raw_text = getattr(doc, "raw_text", "") or ""
    source_type = getattr(doc, "source_type", "")

    if not raw_text.strip():
        return _not_detectable(
            rule_id,
            label,
            "Texto extraído vazio: não é possível avaliar tabelas ou caixas "
            "de texto. n/d — excluída da média por não ser mensurável.",
        )

    pipe_lines, tab_lines, space_lines, weak_space_lines = _classify_layout_lines(
        raw_text
    )
    evidence: list[str] = []
    penalty = 0

    if pipe_lines:
        applied = min(PENALTY_PER_PIPE_LINE * len(pipe_lines), MAX_PIPE_PENALTY)
        penalty += applied
        evidence.append(
            f"{len(pipe_lines)} linha(s) com pipes em formato de tabela — "
            f"-{applied} pts; {_format_evidence(pipe_lines, limit=3)}"
        )
    if tab_lines:
        applied = min(PENALTY_PER_TAB_LINE * len(tab_lines), MAX_TAB_PENALTY)
        penalty += applied
        evidence.append(
            f"{len(tab_lines)} linha(s) com tabulação entre blocos — "
            f"-{applied} pts; {_format_evidence(tab_lines, limit=3)}"
        )
    if space_lines:
        applied = min(PENALTY_PER_SPACE_LINE * len(space_lines), MAX_SPACE_PENALTY)
        penalty += applied
        evidence.append(
            f"{len(space_lines)} linha(s) com colunas separadas por 4+ espaços "
            f"— -{applied} pts; {_format_evidence(space_lines, limit=3)}"
        )
    if weak_space_lines:
        applied = min(
            PENALTY_PER_WEAK_SPACE_LINE * len(weak_space_lines),
            MAX_WEAK_SPACE_PENALTY,
        )
        penalty += applied
        evidence.append(
            f"{len(weak_space_lines)} linha(s) com 3+ blocos curtos separados "
            f"por espaços (indício fraco) — -{applied} pts; "
            f"{_format_evidence(weak_space_lines, limit=2)}"
        )

    metadata = _metadata_map(doc)
    has_textbox_metadata = any(
        key in metadata
        for key in _TEXTBOX_COUNT_KEYS + ("has_textboxes", "contains_textboxes")
    )

    table_count, table_key, table_found = _metadata_int_key(doc, _TABLE_COUNT_KEYS)
    if table_found:
        if table_count is None:
            if source_type == "docx" and not evidence and not has_textbox_metadata:
                return _not_detectable(
                    rule_id,
                    label,
                    "Metadado de tabelas (table_count) presente, porém inválido "
                    "para um DOCX e sem evidências de texto: não é possível "
                    "confirmar a ausência de tabelas com segurança. n/d — "
                    "excluída da média por não ser mensurável.",
                )
            evidence.append(f"{table_key} inválido no metadado (ignorado)")
        elif table_count > 0:
            applied = min(PENALTY_PER_TABLE * table_count, MAX_TABLE_PENALTY)
            penalty += applied
            evidence.append(
                f"{table_count} tabela(s) no documento "
                f"({table_key}={table_count}) — -{applied} pts"
            )
        else:
            evidence.append(f"{table_key}=0: nenhuma tabela declarada no metadado")
    elif source_type == "docx":
        if not evidence and not has_textbox_metadata:
            return _not_detectable(
                rule_id,
                label,
                "Metadado table_count ausente para um DOCX e texto sem sinais "
                "de tabela: não é possível confirmar a ausência de tabelas "
                "com segurança. n/d — excluída da média por não ser "
                "mensurável.",
            )
        evidence.append(
            "table_count ausente no metadado DOCX; avaliado apenas por texto"
        )

    textbox_count, textbox_key, textbox_found = _metadata_int_key(
        doc, _TEXTBOX_COUNT_KEYS
    )
    if textbox_found:
        if textbox_count is None:
            evidence.append(f"{textbox_key} inválido no metadado (ignorado)")
        elif textbox_count > 0:
            applied = min(PENALTY_PER_TEXTBOX * textbox_count, MAX_TEXTBOX_PENALTY)
            penalty += applied
            evidence.append(
                f"{textbox_count} caixa(s) de texto "
                f"({textbox_key}={textbox_count}) — -{applied} pts"
            )
        else:
            evidence.append(f"{textbox_key}=0: nenhuma caixa de texto declarada")
    else:
        has_textboxes, flag_found = _metadata_bool(
            doc, ("has_textboxes", "contains_textboxes")
        )
        if flag_found and has_textboxes:
            penalty += 30
            evidence.append("metadado has_textboxes=true — -30 pts")
        elif flag_found:
            evidence.append("has_textboxes=false")

    score = _clamp(100 - penalty)

    if score == 100:
        explanation = (
            "Nenhuma evidência de tabela ou caixa de texto nos sinais analisados "
            "(sem pipes, tabulações ou blocos de 4+ espaços). "
        )
        if evidence:
            explanation += "Metadado: " + "; ".join(evidence) + ". "
        else:
            explanation += "Nenhum metadado de tabela/caixa informado. "
        if source_type == "pdf":
            explanation += (
                "Em PDF, tabelas desenhadas e caixas de texto podem não deixar "
                "marcas no texto extraído; esta nota não substitui inspeção "
                "visual ou metadados de layout. "
            )
        explanation += "Nota 100 por ausência de evidências nos sinais verificados."
        return _result(rule_id, label, score, explanation)

    detail = "; ".join(evidence) if evidence else "sem metadado"
    return _result(
        rule_id,
        label,
        score,
        f"Penalidade proporcional por evidências de estrutura tabular/colunas: "
        f"{detail}. Nota {score}/100. As evidências indicam indícios de tabela "
        f"ou colunas; a confirmação visual definitiva pode exigir inspeção do "
        f"arquivo original.",
    )


# ---------------------------------------------------------------------------
# F3.3 — Detecção bilíngue de cabeçalhos de seção
# ---------------------------------------------------------------------------
#
# As quatro seções-chave têm sinônimos em português e inglês. A checagem é
# linha a linha e exige que a linha inteira seja um cabeçalho conhecido: isso
# evita falsos positivos quando o termo aparece dentro de um parágrafo ou de
# uma entrada de experiência (ex.: "Experiência em Python, 2020-2022").
#
# A comparação ignora acentos (NFKD + combining marks), maiúsculas/minúsculas
# e pontuação final, e aceita marcação Markdown leve (##, **...**), bullets e
# numeração, que costumam aparecer em currículos extraídos.

#: Ordem canônica das seções-chave (nota e explicações).
HEADING_CATEGORIES: tuple[str, ...] = (
    "resumo",
    "experiencia",
    "formacao",
    "habilidades",
)

#: Rótulo de cada seção para relatório e para os campos ``found``/``missing``.
HEADING_CATEGORY_LABELS: dict[str, str] = {
    "resumo": "Resumo/Summary",
    "experiencia": "Experiência/Experience",
    "formacao": "Formação/Education",
    "habilidades": "Habilidades/Skills",
}

#: Pontos por seção encontrada: 4 seções x 25 = nota máxima de 100.
HEADING_POINTS_PER_SECTION = 25

#: Sinônimos aceitos por idioma. Podem ter acentos; a comparação os ignora.
_HEADING_SYNONYMS: dict[str, dict[str, tuple[str, ...]]] = {
    "resumo": {
        "pt": ("Resumo", "Resumo Profissional", "Perfil Profissional", "Perfil"),
        "en": ("Summary", "Professional Summary", "Professional Profile", "Profile"),
    },
    "experiencia": {
        "pt": (
            "Experiência",
            "Experiência Profissional",
            "Histórico de Experiência",
        ),
        "en": (
            "Experience",
            "Work Experience",
            "Professional Experience",
            "Work History",
        ),
    },
    "formacao": {
        "pt": (
            "Formação",
            "Formação Acadêmica",
            "Educação",
            "Educação Acadêmica",
        ),
        "en": ("Education", "Education and Training", "Academic Background"),
    },
    "habilidades": {
        "pt": (
            "Habilidades",
            "Habilidades Técnicas",
            "Competências",
            "Competências Técnicas",
        ),
        "en": (
            "Skills",
            "Technical Skills",
            "Core Competencies",
            "Key Skills",
            "Competencies",
        ),
    },
}


def _fold_text(value: str) -> str:
    """Normaliza texto para comparação: sem acentos, minúsculas e espaços únicos."""
    decomposed = unicodedata.normalize("NFKD", value)
    without_accents = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    return " ".join(without_accents.casefold().split())


def _build_heading_index(language: str) -> dict[str, tuple[str, str]]:
    """Mapeia sinônimo normalizado -> ``(categoria, sinônimo original)``."""
    index: dict[str, tuple[str, str]] = {}
    for category in HEADING_CATEGORIES:
        for synonym in _HEADING_SYNONYMS[category][language]:
            index.setdefault(_fold_text(synonym), (category, synonym))
    return index


_HEADING_INDEX_BY_LANG: dict[str, dict[str, tuple[str, str]]] = {
    language: _build_heading_index(language) for language in ("pt", "en")
}

#: Marca de cabeçalho Markdown no início da linha (até 6 níveis, até 3 espaços).
_MARKDOWN_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s*")

#: Marcadores de lista comuns que podem preceder um cabeçalho.
_LEADING_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*•·]\s+|\d{1,2}[.)]\s+)")

#: Envolvente de formatação inline (``**texto**`, ``__texto__``, `` `texto` ``).
_MARKUP_WRAP_RE = re.compile(r"^(?P<marker>\*{1,3}|_{1,3}|`)(?P<inner>.*?)(?P=marker)$")

#: Pontuação e separadores aceitos no fim de um cabeçalho.
_TRAILING_PUNCTUATION_CHARS = " \t.:;,-–—_·"


def _normalize_heading_line(line: str) -> str:
    """Normaliza uma linha para a comparação de cabeçalhos.

    Remove marcação de cabeçalho Markdown, marcador de lista, formatação
    inline e pontuação final, depois aplica ``_fold_text``. O restante precisa
    ser exatamente um sinônimo conhecido para a linha ser reconhecida.
    """
    cleaned = _MARKDOWN_HEADING_RE.sub("", line.strip(), count=1)
    cleaned = _LEADING_LIST_MARKER_RE.sub("", cleaned, count=1)
    cleaned = _MARKUP_WRAP_RE.sub(r"\g<inner>", cleaned, count=1)
    cleaned = cleaned.strip(_TRAILING_PUNCTUATION_CHARS + "?!")
    return _fold_text(cleaned)


def _normalize_language(lang: str) -> str:
    """Normaliza ``pt``/``en``, aceitando variantes como ``pt-BR``/``en-US``."""
    if not isinstance(lang, str):
        raise ValueError("lang deve ser uma string ('pt' ou 'en')")  # noqa: TRY004 - contrato: ValueError (ver testes)
    language = lang.strip().lower().split("-", 1)[0]
    if language not in _HEADING_INDEX_BY_LANG:
        supported = " ou ".join(sorted(_HEADING_INDEX_BY_LANG))
        raise ValueError(f"idioma não suportado: {lang!r}; use {supported}")
    return language


def check_standard_headings(text: str, lang: str = "pt") -> RuleResult:
    """Verifica cabeçalhos de seção padrão isolados em linha própria.

    Percorre ``text`` linha a linha e marca uma seção como encontrada quando a
    linha inteira, após normalização (acentos, caixa, marcadores Markdown/de
    lista e pontuação final), coincide com um dos sinônimos da seção no idioma
    ``lang``. Cada seção encontrada vale 25 pontos; as quatro
    (``Resumo/Summary``, ``Experiência/Experience``, ``Formação/Education``
    e ``Habilidades/Skills``) somam 100.

    Args:
        text: texto normalizado extraído do currículo.
        lang: idioma do currículo, ``pt`` ou ``en`` (variantes como
            ``pt-BR``/``en-US`` são aceitas).

    Returns:
        :class:`RuleResult` com nota 0-100, os rótulos das seções encontradas
        e ausentes (``found``/``missing``) e uma explicação que lista as linhas
        reconhecidas. Quando a nota é inferior a 100, a explicação recomenda
        cabeçalhos convencionais isolados em linha própria.

    Raises:
        ValueError: se ``lang`` não for um idioma suportado.
    """
    language = _normalize_language(lang)
    index = _HEADING_INDEX_BY_LANG[language]

    found: dict[str, str] = {}
    for raw_line in (text or "").splitlines():
        folded = _normalize_heading_line(raw_line)
        if not folded:
            continue
        hit = index.get(folded)
        if hit is None:
            continue
        category, _synonym = hit
        if category not in found:
            found[category] = raw_line.strip()

    missing = [category for category in HEADING_CATEGORIES if category not in found]
    score = HEADING_POINTS_PER_SECTION * len(found)
    found_labels = tuple(
        HEADING_CATEGORY_LABELS[category]
        for category in HEADING_CATEGORIES
        if category in found
    )
    missing_labels = tuple(HEADING_CATEGORY_LABELS[category] for category in missing)

    if score == 100:
        details = "; ".join(
            f"{HEADING_CATEGORY_LABELS[category]} ('{found[category]}')"
            for category in HEADING_CATEGORIES
            if category in found
        )
        explanation = (
            f"4 de 4 seções padrão encontradas em linhas próprias "
            f"(idioma {language}): {details}. Nota 100."
        )
    else:
        parts: list[str] = []
        if found:
            details = "; ".join(
                f"{HEADING_CATEGORY_LABELS[category]} ('{found[category]}')"
                for category in HEADING_CATEGORIES
                if category in found
            )
            parts.append(f"Encontradas: {details}")
        if missing:
            parts.append(
                "Ausentes: "
                + ", ".join(HEADING_CATEGORY_LABELS[category] for category in missing)
            )
        recommendation = (
            "Recomenda o uso de cabeçalhos convencionais isolados em linha "
            "própria (ex.: 'Resumo', 'Experiência', 'Formação', 'Habilidades'), "
            "sem texto acrescentado na mesma linha."
        )
        explanation = (
            f"{len(found)} de 4 seções padrão reconhecíveis (idioma {language}). "
            + " ".join(parts)
            + f" Nota {score}. "
            + recommendation
        )

    return RuleResult(
        rule_id="cabecalhos_reconheciveis",
        label="Cabeçalhos reconhecíveis",
        score=score,
        explanation=explanation,
        found=found_labels,
        missing=missing_labels,
    )


# ---------------------------------------------------------------------------
# F3.4 — Validação de contato no corpo do documento
# ---------------------------------------------------------------------------
#
# A regra atribui 50 pontos por item legível: 50 para um e-mail válido e
# 50 para um telefone válido (formatos BR e internacionais). O total é
# 100 com os dois, 50 com apenas um e 0 com nenhum.
#
# A explicação não repete o e-mail nem o telefone encontrados (nem cita
# valores ausentes): o resultado não carrega PII para fora do processo. A
# checagem é local (``re``) e não gera tráfego de rede.
#
# Falsos positivos evitados:
#   * anos e faixas de anos ("2021-2025", "2020-2024"): 8 dígitos no total
#     e sem blocos de telefone;
#   * datas ("01/2021", "01/01/2021", "2021-01-15"): a barra não é
#     separadora aceita e os blocos não fecham 10/11 dígitos;
#   * CEPs ("12345-678"): 8 dígitos, fora do intervalo de 10/11;
#   * CPF formatado ("123.456.789-01"): os pontos quebram os blocos;
#   * e-mails malformados ("ana@", "ana@localhost", "ana@domain.123").
#
# Formatos aceitos de telefone:
#   BR:            (11) 98765-4321 | 11 98765-4321 | (11) 3333-4444
#                  11 3333-4444 | 11987654321 | 1198765432
#   Internacional: +55 (11) 98765-4321 | +55 11 98765-4321
#                  +1-555-0199 | +351 912 345 678 | 0055 11 98765-4321
#
# Limitação conhecida: um CPF escrito sem formatação (11 dígitos) é
# indistinguível, por regex, de um celular BR válido; nesse caso a checagem
# é conservadora e considera telefone. A validação semântica de CPF está
# fora do escopo desta regra.

#: E-mail: parte local sem pontos consecutivos/terminais, domínio com rótulos
#: válidos e TLD alfabético de 2 a 24 caracteres. Exige ponto no domínio
#: (rejeita "ana@localhost") e TLD numérico (rejeita IPs).
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._+\-])"
    r"[A-Za-z0-9_%+\-]+(?:\.[A-Za-z0-9_%+\-]+)*"
    r"@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,24}"
    r"(?![A-Za-z0-9\-])"
)

#: Telefone brasileiro com código de país ("+55"/"0055"): DDD com ou sem
#: parênteses, 4-5 dígitos e 4 dígitos (10/11 dígitos sem o país).
_PHONE_BR_COUNTRY_RE = re.compile(
    r"(?<![\w])(?:\+|00)\s*55[\s.\-]?"
    r"(?:\(\s*\d{2}\s*\)|\d{2})[\s.\-]?\d{4,5}[\s.\-]?\d{4}"
    r"(?!\w)"
)

#: Telefone brasileiro sem código de país: DDD entre parênteses ou não,
#: 4-5 dígitos e 4 dígitos, ou 10/11 dígitos contínuos. A barra ("/") não
#: é separadora, o que impede datas.
_PHONE_BR_RE = re.compile(
    r"(?<![\w])"
    r"(?:"
    r"\(\s*\d{2}\s*\)\s*[\s.\-]?\d{4,5}[\s.\-]?\d{4}"
    r"|"
    r"\d{2}\s*[\s.\-]?\d{4,5}[\s.\-]?\d{4}"
    r"|"
    r"\d{10,11}"
    r")"
    r"(?!\w)"
)

#: Telefone internacional com prefixo de país e 8-15 dígitos, com separador
#: opcional entre dígitos (espaço, hífen ou ponto). Cobre "+1-555-0199" e
#: números sem formatação; parênteses são tratados pelo padrão BR acima.
_PHONE_INTL_RE = re.compile(
    r"(?<![\w])(?:\+|00)"
    r"\d(?:[-\s.]?\d){7,14}"
    r"(?!\w)"
)


def _has_valid_email(text: str) -> bool:
    """True quando há ao menos um e-mail válido em ``text``."""
    return _EMAIL_RE.search(text) is not None


def _has_valid_phone(text: str) -> bool:
    """True quando há ao menos um telefone válido (BR ou internacional)."""
    return bool(
        _PHONE_BR_RE.search(text)
        or _PHONE_BR_COUNTRY_RE.search(text)
        or _PHONE_INTL_RE.search(text)
    )


def check_contact_in_body(text: str) -> RuleResult:
    """Verifica e-mail e telefone no corpo do texto extraído.

    A regra dá 50 pontos por item legível: 50 para um e-mail válido e 50
    para um telefone válido (formatos BR e internacionais). Assim, o
    resultado é 100 com ambos, 50 com apenas um e 0 com nenhum. Quando um
    item falta, a explicação nomeia especificamente o que não foi encontrado
    no corpo do texto extraído.

    A função não repete no resultado o e-mail nem o telefone encontrados
    (nem os ausentes), preservando a privacidade dos dados do candidato: o
    ``RuleResult`` carrega apenas o veredito e o diagnóstico textual.

    Args:
        text: texto normalizado extraído do currículo (corpo do documento).

    Returns:
        :class:`RuleResult` com ``rule_id`` ``check_contact_in_body``
        (canônico ``contato_no_corpo``), rótulo "Contato no corpo", nota
        0/50/100 e explicação em português.

    Raises:
        TypeError: se ``text`` não for uma string.
    """
    if not isinstance(text, str):
        raise TypeError("text deve ser texto.")

    has_email = _has_valid_email(text)
    has_phone = _has_valid_phone(text)

    if has_email and has_phone:
        score = 100
        explanation = (
            "E-mail e telefone válidos encontrados no corpo do texto "
            "extraído. Nota 100."
        )
    elif has_email:
        score = 50
        explanation = (
            "E-mail válido encontrado, mas o telefone não foi encontrado no "
            "corpo do texto extraído. Nota 50: falta o telefone."
        )
    elif has_phone:
        score = 50
        explanation = (
            "Telefone válido encontrado, mas o e-mail não foi encontrado no "
            "corpo do texto extraído. Nota 50: falta o e-mail."
        )
    else:
        score = 0
        explanation = (
            "Nenhum e-mail válido nem telefone válido encontrados no corpo "
            "do texto extraído. Nota 0."
        )

    return RuleResult(
        rule_id="check_contact_in_body",
        label="Contato no corpo",
        score=score,
        explanation=explanation,
    )


# ---------------------------------------------------------------------------
# F3.5 — Consistência de formatos de data
# ---------------------------------------------------------------------------
#
# A regra não julga se uma data é "correta": classifica cada data detectada
# pela família de formato (o formato, não o idioma) e penaliza a diversidade.
#
#   MM/AAAA     01/2021, 7/2021
#   MM/AA       01/22
#   DD/MM/AAAA  01/01/2021
#   DD/MM/AA    01/01/21
#   AAAA-MM     2021-01 (e 2021-01-15)
#   MMM AAAA     Jan 2021, Março de 2024
#   MMM AA       Jan 21, Feb 22
#
# "Atual", "Present", "Presente" e afins são termos de vigência, não datas:
# não formam família e não quebram o padrão. Sem data reconhecida, a regra é
# n/d — não atribuímos 0, pois ausência de datas não indica inconsistência.
#
# Escores (contrato F3.5): 1 família -> 100; 2 famílias -> 60; 3+ -> 30.
#
# Limitações conhecidas: não há suporte a formatos com ponto ("01.2021"),
# formato ano-primeiro em português ("2021 janeiro") nem data com dia no
# formato ISO com mês nomeado ("2021-Jan"); elas simplesmente não são
# reconhecidas e, se forem as únicas do texto, a regra volta a ser n/d.

#: Escores da regra por quantidade de famílias de formato.
SCORE_SINGLE_FAMILY = 100
SCORE_TWO_FAMILIES = 60
SCORE_THREE_OR_MORE_FAMILIES = 30

#: Meses em português e inglês, nome completo e abreviação. A ordem interna
#: não importa: a alternância é ordenada por comprimento (decrescente) para
#: que "março" seja testado antes de "mar" e "sept" antes de "sep".
_MONTHS_PT_LONG = (
    "janeiro",
    "fevereiro",
    "março",
    "abril",
    "maio",
    "junho",
    "julho",
    "agosto",
    "setembro",
    "outubro",
    "novembro",
    "dezembro",
)
_MONTHS_EN_LONG = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
_MONTHS_PT_ABBR = (
    "jan",
    "fev",
    "mar",
    "abr",
    "mai",
    "jun",
    "jul",
    "ago",
    "set",
    "out",
    "nov",
    "dez",
)
_MONTHS_EN_ABBR = (
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
)

#: Nomes de mês únicos, preservando a primeira ocorrência (ex.: "mar" é
#: abreviação em português e inglês; "mai" é PT e "may" é EN).
_MONTH_NAMES = tuple(
    dict.fromkeys(_MONTHS_PT_LONG + _MONTHS_EN_LONG + _MONTHS_PT_ABBR + _MONTHS_EN_ABBR)
)
_MONTH_ALT = "|".join(
    re.escape(name) for name in sorted(_MONTH_NAMES, key=len, reverse=True)
)

#: Uma data por ocorrência. A alternância vai da mais específica para a mais
#: genérica e cada família tem um grupo nomeado, para que a mesma substring
#: não seja contada em duas famílias. Os limites (\d, /, \w) evitam que
#: trechos de números, telefones ou datas completas sejam lidos como
#: meses/anos soltos.
_DATE_RE = re.compile(
    r"(?<![\d/])(?P<iso>\d{4}-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?)(?!\d)"
    r"|(?<![\d/])(?P<full_slash>\d{1,2}/\d{1,2}/(?:\d{4}|\d{2}))(?!\d)"
    r"|(?<![\d/])(?P<slash_year>(?:0[1-9]|1[0-2])/(?:\d{4}|\d{2}))(?!\d)"
    r"|(?<!\w)(?P<mon_name>" + _MONTH_ALT + r")\.?\s+(?:de\s+)?"
    r"(?P<mon_year>\d{4}|\d{2})(?!\d)",
    re.IGNORECASE,
)


def _date_family(match: re.Match[str]) -> str:
    """Nome da família de formato de uma ocorrência de ``_DATE_RE``."""
    if match.group("iso"):
        return "AAAA-MM"
    full_slash = match.group("full_slash")
    if full_slash:
        year = full_slash.rsplit("/", 1)[1]
        return "DD/MM/AAAA" if len(year) == 4 else "DD/MM/AA"
    slash_year = match.group("slash_year")
    if slash_year:
        year = slash_year.rsplit("/", 1)[1]
        return "MM/AAAA" if len(year) == 4 else "MM/AA"
    year = match.group("mon_year") or ""
    return "MMM AAAA" if len(year) == 4 else "MMM AA"


def check_date_consistency(text: str) -> RuleResult:
    """Verifica se todas as datas do currículo usam a mesma família de formato.

    Classifica cada data encontrada por família (``MM/AAAA``, ``MM/AA``,
    ``DD/MM/AAAA``, ``DD/MM/AA``, ``AAAA-MM``, ``MMM AAAA`` ou ``MMM AA``),
    aceita abreviações de mês em português e inglês e ignora termos de
    vigência (``Atual``, ``Present``, ``Presente``). A nota é 100 com uma
    família, 60 com duas e 30 com três ou mais; sem data reconhecida, o
    resultado é ``n/d`` (``score=None``).

    Args:
        text: texto normalizado extraído do currículo.

    Returns:
        :class:`RuleResult` com a nota, o rótulo e uma explicação em português
        que lista as famílias encontradas e a contagem de ocorrências de cada
        uma. Quando não há datas, ``score`` é ``None`` e a explicação começa
        com ``n/d``.

    Raises:
        TypeError: se ``text`` não for uma string.
    """
    if not isinstance(text, str):
        raise TypeError("text deve ser texto.")

    counts: dict[str, int] = {}
    for match in _DATE_RE.finditer(text):
        family = _date_family(match)
        counts[family] = counts.get(family, 0) + 1

    if not counts:
        return RuleResult(
            rule_id="check_date_consistency",
            label="Datas consistentes",
            score=None,
            explanation=(
                "n/d: nenhuma data reconhecida no texto; a consistência de "
                "formatos não pode ser avaliada (ausência de datas não é "
                "tratada como inconsistência)."
            ),
        )

    # Ordem estável: mais ocorrências primeiro e, na empate, o nome da família
    # (evita explicações não determinísticas).
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    detail = "; ".join(f"{family} ({count})" for family, count in ordered)
    families = len(counts)

    if families == 1:
        score = SCORE_SINGLE_FAMILY
        explanation = (
            f"1 família de data detectada ({detail}); formato consistente — nota 100."
        )
    elif families == 2:
        score = SCORE_TWO_FAMILIES
        explanation = (
            f"2 formatos de data misturados ({detail}); nota 60: padronize o "
            "formato para o ATS calcular o tempo de experiência sem "
            "ambiguidade."
        )
    else:
        score = SCORE_THREE_OR_MORE_FAMILIES
        explanation = (
            f"{families} formatos de data detectados ({detail}); nota 30: há "
            "muita diversidade de formatos — padronize o currículo para evitar "
            "erro de cálculo no ATS."
        )

    return RuleResult(
        rule_id="check_date_consistency",
        label="Datas consistentes",
        score=score,
        explanation=explanation,
    )


# ---------------------------------------------------------------------------
# F3.6 — Agregação das regras, nota geral e simulação por perfil de parser
# ---------------------------------------------------------------------------
#
# Contrato (US-3.6):
#
#   calculate_parser_scores(results, parsers_cfg) -> dict[str, int | None]
#       Nota ponderada de cada perfil (0-100). Regras com score None ("n/d")
#       NÃO entram como zero: os pesos do perfil são renormalizados apenas
#       entre as regras mensuráveis (a soma dos pesos usados vira 1.0). Se
#       nenhuma regra mensurável tiver peso > 0 naquele perfil, a nota é None
#       (n/d), pois não há base para calcular.
#
#   calculate_overall_score(results) -> int | None
#       Média aritmética simples das regras mensuráveis, ignorando "n/d".
#
#   evaluate_ats_rules(doc, parsers_config, lang, results=None) -> ATSReport
#       Orquestra as regras (quando ``results`` não é informado), calcula a
#       nota geral e as notas por parser e devolve um ATSReport com metadados
#       de transparência (notes), inclusive o aviso de que as notas por parser
#       são estimativas e não garantiam aprovação real.
#
# Identificadores: a config usa as chaves canônicas de RULE_ORDER
# (``rende_texto``, ``uma_coluna_so``, ...). O ``check_text_yield`` devolve
# ``check_text_yield``; ``canonical_rule_id`` traduz esse alias para
# ``rende_texto`` para que a matriz de pesos case com o resultado da regra.
#
# As seis regras canônicas são avaliadas por padrão em
# ``_default_rule_results``: ``check_text_yield`` (``rende_texto``),
# ``check_single_column`` (``uma_coluna_so``),
# ``check_no_tables_or_textboxes`` (``sem_tabela_caixa_texto``),
# ``check_contact_in_body`` (``contato_no_corpo``),
# ``check_standard_headings`` (``cabecalhos_reconheciveis``) e
# ``check_date_consistency`` (``datas_consistentes``). Informar ``results``
# substitui essa avaliação padrão; nesse caso a agregação usa apenas o que
# for passado.
#
#: Alias de ``rule_id`` -> chave canônica em ``config/parsers.yaml``.
#: As funções públicas expõem o id da função (``check_single_column``) e a
#: chave canônica da configuração (``uma_coluna_so``); o mapeamento mantém
#: ambos equivalentes na agregação, como já faz para ``check_text_yield``.
_RULE_ID_ALIASES: dict[str, str] = {
    "check_text_yield": "rende_texto",
    "check_single_column": "uma_coluna_so",
    "check_no_tables_or_textboxes": "sem_tabela_caixa_texto",
    "check_contact_in_body": "contato_no_corpo",
    "check_date_consistency": "datas_consistentes",
}

#: Aviso obrigatório sobre o caráter estimativo das notas por parser.
_ESTIMATE_DISCLAIMER = (
    "Transparência: as notas por parser (Workday, Greenhouse, Taleo, Lever, "
    "iCIMS, Resume Matcher e open-resume) são ESTIMATIVAS calculadas a partir "
    "das regras estruturais documentadas e da matriz de pesos de "
    "config/parsers.yaml. Elas não garantem aprovação, triagem nem resultado "
    "real em nenhum ATS/portal: cada sistema tem filtros, ordenação, parsing "
    "e critérios próprios, que podem produzir resultados diferentes. Servem "
    "para comparar como o currículo se saúde em perfis de leitura diferentes."
)


def canonical_rule_id(rule_id: str) -> str:
    """Normaliza ``rule_id`` para a chave canônica usada em ``parsers.yaml``.

    Args:
        rule_id: identificador de uma regra (``check_text_yield`` ou a chave
            canônica ``rende_texto``).

    Returns:
        O identificador canônico (``check_text_yield`` -> ``rende_texto``);
        qualquer outro valor é devolvido inalterado.
    """
    if not isinstance(rule_id, str):
        raise TypeError("rule_id deve ser texto.")
    return _RULE_ID_ALIASES.get(rule_id, rule_id)


def _as_rule_results(results: Sequence[RuleResult]) -> list[RuleResult]:
    """Valida e materializa a sequência de resultados."""
    if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
        raise TypeError("results deve ser uma sequência de RuleResult.")
    return list(results)


def _rule_id(result: RuleResult) -> str:
    """Retorna o ``rule_id`` de um resultado, aceitando o alias curto ``id``."""
    rule_id = getattr(result, "rule_id", None)
    if rule_id is None:
        rule_id = getattr(result, "id", None)
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise ValueError("cada RuleResult precisa ter um rule_id textual.")
    return rule_id


def _validate_score(result: RuleResult) -> float | None:
    """Retorna a nota numérica de ``result`` ou ``None`` para ``n/d``.

    Levanta ``ValueError`` quando a nota não é numérica, não é finita ou está
    fora do intervalo contrato 0-100 (evita calcular médias com dados inválidos).
    """
    score = getattr(result, "score", None)
    if score is None:
        return None
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(  # noqa: TRY004 - contrato: ValueError (ver testes)
            f"nota da regra '{_rule_id(result)}' deve ser numérica ou None; "
            f"recebido {score!r} ({type(score).__name__})."
        )
    number = float(score)
    if not math.isfinite(number) or not 0.0 <= number <= 100.0:
        raise ValueError(
            f"nota da regra '{_rule_id(result)}' fora do intervalo 0-100: {score!r}."
        )
    return number


def _measurable_by_rule(
    results: Sequence[RuleResult],
) -> dict[str, RuleResult]:
    """Mapa ``regra canônica -> RuleResult`` apenas com regras mensuráveis."""
    measurable: dict[str, RuleResult] = {}
    for result in results:
        if getattr(result, "score", None) is None:
            continue
        _validate_score(result)
        rule_id = canonical_rule_id(_rule_id(result))
        if rule_id in measurable:
            raise ValueError(
                f"regra '{rule_id}' apareceu mais de uma vez nos resultados; "
                "cada regra deve ser avaliada uma única vez."
            )
        measurable[rule_id] = result
    return measurable


def _round_score(value: float) -> int:
    """Arredonda para o inteiro mais próximo (meio para cima) e limita 0-100."""
    return max(0, min(100, math.floor(value + 0.5)))


def _weighted_profile_score(
    profile: ParserProfile, measurable: dict[str, RuleResult]
) -> int | None:
    """Nota ponderada de um perfil, renormalizada pelas regras mensuráveis."""
    weighted_sum = 0.0
    weight_sum = 0.0
    for rule_id in RULE_ORDER:
        weight = float(profile.weights.get(rule_id, 0.0))
        if weight <= 0.0:
            continue
        result = measurable.get(rule_id)
        if result is None:
            # "n/d": fora do numerador e do denominador — não é zero.
            continue
        weighted_sum += weight * _validate_score(result)
        weight_sum += weight
    if weight_sum <= 0.0:
        return None
    return _round_score(weighted_sum / weight_sum)


def calculate_parser_scores(
    results: Sequence[RuleResult], parsers_cfg: ParsersConfig
) -> dict[str, int | None]:
    """Calcula a nota ponderada de cada perfil de parser.

    Para cada perfil, a nota é a média ponderada das regras com nota 0-100,
    usando os pesos daquele perfil renormalizados pela soma dos pesos das
    regras efetivamente mensuráveis. Regras ``score=None`` (``n/d``) são
    excluídas — não contam como zero nem reduzem o denominador.

    Args:
        results: resultados das regras estruturais (pode conter ``n/d``).
        parsers_cfg: matriz de pesos carregada de ``config/parsers.yaml``.

    Returns:
        Dicionário ``nome_do_parser -> nota (0-100)`` na ordem da configuração.
        O valor é ``None`` quando aquele perfil não tem nenhuma regra
        mensurável com peso > 0 (nota ``n/d``, não zero).

    Raises:
        TypeError: se ``parsers_cfg`` não for um :class:`ParsersConfig` ou
            ``results`` não for uma sequência.
        ValueError: se uma nota estiver fora de 0-100, não for numérica ou
            se a mesma regra aparecer mais de uma vez.
    """
    if not isinstance(parsers_cfg, ParsersConfig):
        raise TypeError(
            "parsers_cfg deve ser um ParsersConfig carregado de config/parsers.yaml."
        )
    measurable = _measurable_by_rule(results)
    scores: dict[str, int | None] = {}
    for name in parsers_cfg.parsers:
        scores[name] = _weighted_profile_score(parsers_cfg.get(name), measurable)
    return scores


def calculate_overall_score(
    results: Sequence[RuleResult],
) -> int | None:
    """Calcula a nota geral como a média das regras avaliáveis.

    Regras com ``score=None`` (``n/d``) são ignoradas e não contam como zero.
    Quando não há nenhuma regra mensurável, o retorno é ``None`` (``n/d``).

    Args:
        results: resultados das regras estruturais.

    Returns:
        Nota inteira de 0-100 ou ``None`` quando não há regra mensurável.
        Regras com id fora da matriz canônica (``RULE_ORDER``) não entram na
        média — elas são ignoradas e reportadas em ``evaluate_ats_rules``.
    """
    results = _as_rule_results(results)
    measurable = _measurable_by_rule(results)
    scores = [
        float(result.score)
        for rule_id, result in measurable.items()
        if rule_id in RULE_ORDER
    ]
    if not scores:
        return None
    return _round_score(math.fsum(scores) / len(scores))


def _default_rule_results(doc: Any, lang: str) -> list[RuleResult]:
    """Avalia as regras estruturais já implementadas a partir do documento."""
    if doc is None:
        raise TypeError("doc deve ser um ParsedDocument (não pode ser None).")
    normalized = getattr(doc, "normalized_text", "") or ""
    return [
        check_text_yield(normalized),
        check_single_column(doc),
        check_no_tables_or_textboxes(doc),
        check_standard_headings(normalized, lang),
        check_contact_in_body(normalized),
        check_date_consistency(normalized),
    ]


def evaluate_ats_rules(
    doc: Any,
    parsers_config: ParsersConfig,
    lang: str = "pt",
    results: Sequence[RuleResult] | None = None,
) -> ATSReport:
    """Avalia as regras e consolida a nota geral e as notas por parser.

    Quando ``results`` não é informado, roda as checagens estruturais sobre
    ``doc`` (texto normalizado + metadados de extração). A função é a porta de
    entrada do contrato de US-3.6: ``evaluate_ats_rules(doc, parsers_config,
    lang) -> ATSReport``.

    As regras ``n/d`` não entram como zero: a nota geral é a média das regras
    mensuráveis e cada perfil renormaliza seus pesos entre as regras
    mensuráveis. Os metadados ``notes`` deixam explícito que as notas por
    parser são estimativas baseadas em regras documentadas, não garantia de
    aprovação real, e registram quais regras foram excluídas ou ignoradas.

    Args:
        doc: documento extraído (precisa de ``normalized_text`` e, para as
            checagens de layout, de ``raw_text``/``metadata``).
        parsers_config: matriz de pesos de ``config/parsers.yaml``.
        lang: idioma do currículo (``pt``/``en``; variantes aceitas).
        results: resultados já calculados (opcional). Use quando as regras
            ``contato_no_corpo``/``datas_consistentes`` estiverem disponíveis
            ou quando os resultados vierem de outro passo; se omitido, as
            regras implementadas são avaliadas aqui.

    Returns:
        :class:`ATSReport` com ``overall_score``, ``parser_scores``, as regras,
        as contagens e as observações de transparência.

    Raises:
        TypeError: se ``parsers_config`` não for um :class:`ParsersConfig` ou
            ``results`` não for uma sequência de resultados.
        ValueError: se uma nota estiver fora de 0-100, não for numérica, se a
            mesma regra aparecer mais de uma vez ou se ``lang`` for inválido.
    """
    try:  # import tardio: report não depende deste módulo
        from .report import ATSReport
    except ImportError:  # import direto (src/ no sys.path)
        from report import ATSReport

    if not isinstance(parsers_config, ParsersConfig):
        raise TypeError("parsers_config deve ser um ParsersConfig.")
    language = _normalize_language(lang)

    if results is None:
        results = _default_rule_results(doc, language)
    results = _as_rule_results(results)

    measurable = _measurable_by_rule(results)
    parser_scores = calculate_parser_scores(results, parsers_config)
    overall = calculate_overall_score(results)

    notes: list[str] = [_ESTIMATE_DISCLAIMER]
    if measurable:
        notes.append(
            f"Média geral: soma das notas das {len(measurable)} regra(s) "
            f"mensurável(is) dividida por {len(measurable)}; regras com "
            "score None (n/d) não entram como zero."
        )
        notes.append(
            "Cada nota por parser é a média ponderada das regras mensuráveis "
            "com os pesos daquele perfil, renormalizados pela soma dos pesos "
            "das regras efetivamente mensuráveis; regras n/d ou com peso 0 "
            "não contribuem para aquele parser."
        )
    else:
        notes.append(
            "Nenhuma regra mensurável: a nota geral e as notas por parser são "
            "n/d (não foram atribuídas zero)."
        )

    nd_rules = sorted(
        {
            canonical_rule_id(_rule_id(result))
            for result in results
            if getattr(result, "score", None) is None
        }
    )
    if nd_rules:
        notes.append(
            "Regras n/d excluídas do cálculo: "
            + ", ".join(nd_rules)
            + " (sem nota 0-100 a partir do texto puro)."
        )

    unknown = sorted(
        {
            canonical_rule_id(_rule_id(result))
            for result in results
            if canonical_rule_id(_rule_id(result)) not in RULE_ORDER
        }
    )
    if unknown:
        notes.append(
            "Regra(s) fora da matriz de pesos, ignoradas na ponderação: "
            + ", ".join(unknown)
            + "."
        )

    if len(results) < len(RULE_ORDER):
        notes.append(
            f"Nesta execução foram avaliadas {len(results)} das "
            f"{len(RULE_ORDER)} regras estruturais canônicas; a nota reflete "
            "somente essas regras."
        )

    return ATSReport(
        overall_score=overall,
        parser_scores=parser_scores,
        rules=tuple(results),
        rules_total=len(results),
        rules_measurable=len(measurable),
        language=language,
        notes=tuple(notes),
    )

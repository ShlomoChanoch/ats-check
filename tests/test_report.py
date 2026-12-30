"""Testes do relatório Markdown (F5.2 / US-5.2).

Verificam as cinco seções obrigatórias, a nota de transparência, a ausência de
``None`` crus, a ordenação por peso das palavras-chave ausentes e a gravação
com criação dos diretórios pais.
"""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.report import (
    ATSReport,
    CriterionResult,
    KeywordItem,
    MatchResult,
    render_json_report,
    render_markdown_report,
    render_terminal_summary,
    write_json_report,
    write_markdown_report,
)
from src.rules_engine import RuleResult


def _rule(
    rule_id: str,
    score: int | None,
    explanation: str,
    label: str | None = None,
) -> RuleResult:
    return RuleResult(
        rule_id=rule_id,
        label=label or rule_id,
        score=score,
        explanation=explanation,
    )


def _sample_ats(**overrides: object) -> ATSReport:
    rules = (
        _rule("rende_texto", 100, "Texto extraído com 1.200 caracteres úteis."),
        _rule("uma_coluna_so", 80, "Sem indícios de múltiplas colunas."),
        _rule(
            "sem_tabela_caixa_texto",
            90,
            "Nenhuma tabela ou caixa de texto detectada.",
        ),
        _rule(
            "cabecalhos_reconheciveis",
            75,
            "3 de 4 seções padrão reconhecíveis.",
        ),
        _rule("contato_no_corpo", 100, "E-mail e telefone encontrados no corpo."),
        _rule(
            "datas_consistentes",
            None,
            "Formato de data não determinável apenas com texto puro.",
        ),
    )
    data: dict[str, object] = {
        "overall_score": 88,
        "parser_scores": {
            "Workday": 88,
            "Greenhouse": 86,
            "Taleo": 84,
            "Lever": 85,
            "iCIMS": 83,
            "Resume Matcher": 87,
            "open-resume": 85,
        },
        "rules": rules,
        "rules_total": 6,
        "rules_measurable": 5,
        "resume": "curriculo_exemplo.docx",
        "job": "vaga-devops.txt",
        "language": "pt",
        "generated_at": "2026-12-28T17:00:00-03:00",
        "weights_source": "config/weights.yaml",
        "parsers_source": "config/parsers.yaml",
    }
    data.update(overrides)
    return ATSReport(**data)  # type: ignore[arg-type]


def _sample_match(**overrides: object) -> MatchResult:
    criteria = (
        CriterionResult(
            "Tecnologias",
            0.30,
            0.80,
            "8 de 10 tecnologias da vaga presentes no currículo.",
        ),
        CriterionResult(
            "Cargo",
            0.25,
            0.60,
            "Título semelhante, com diferença de senioridade.",
        ),
        CriterionResult("Nível", 0.20, 1.00, "Pleno compatível com a vaga."),
        CriterionResult(
            "Modalidade",
            0.10,
            None,
            "Modalidade não informada na vaga (neutro/redistribuído).",
        ),
        CriterionResult(
            "Localização",
            0.10,
            None,
            "Região não informada na vaga (neutro/redistribuído).",
        ),
        CriterionResult(
            "Salário",
            0.05,
            None,
            "Pretensão salarial não informada (neutro/redistribuído).",
        ),
    )
    data: dict[str, object] = {
        "total_score": 72,
        "criteria": criteria,
        "matched_keywords": (
            KeywordItem("Python", 5),
            KeywordItem("Docker", 3),
            KeywordItem("Kubernetes", 2),
        ),
        "missing_keywords": (
            KeywordItem("Terraform", 4),
            KeywordItem("AWS", 2),
            KeywordItem("Git", 1),
        ),
        "redistributed_criteria": ("Modalidade", "Localização", "Salário"),
    }
    data.update(overrides)
    return MatchResult(**data)  # type: ignore[arg-type]


def _split_table_rows(text: str) -> list[list[str]]:
    """Retorna as linhas de tabelas Markdown, já divididas em células."""
    rows: list[list[str]] = []
    block: list[str] = []

    def flush() -> None:
        if block:
            rows.append(list(block))
            block.clear()

    for line in text.splitlines():
        if line.lstrip().startswith("|"):
            block.append(line)
        else:
            flush()
    flush()
    return rows


def _cell_count(line: str) -> int:
    """Conta células de uma linha de tabela, respeitando ``\\|`` escapado."""
    parts = re.split(r"(?<!\\)\|", line.strip())
    return len(parts) - 2


class MarkdownReportTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_five_sections_and_transparency(self) -> None:
        text = render_markdown_report(_sample_ats(), _sample_match())

        headings = re.findall(r"^## .+$", text, flags=re.MULTILINE)
        self.assertEqual(
            headings,
            [
                "## 1. Nota Geral ATS e Tabela por Parser",
                "## 2. Checklist de Regras",
                "## 3. Nota de Transparência",
                "## 4. Score da Vaga — Abertura por Critério",
                "## 5. Palavras-chave: Encontradas vs. Ausentes",
            ],
        )
        self.assertIn("Nota de Transparência", text)
        self.assertIn("estimativas", text)
        self.assertIn("não garantem aprovação", text)
        self.assertIn("Workday", text)
        self.assertIn("Greenhouse", text)
        self.assertIn("Taleo", text)
        self.assertIn("Lever", text)
        self.assertIn("iCIMS", text)
        self.assertIn("Resume Matcher", text)
        self.assertIn("open-resume", text)

    def test_report_has_five_sections(self) -> None:
        text = render_markdown_report(_sample_ats(), _sample_match())
        self.assertEqual(len(re.findall(r"^## ", text, flags=re.MULTILINE)), 5)

    def test_none_rendered_as_nd_and_no_raw_none(self) -> None:
        ats = _sample_ats(overall_score=None)
        match = _sample_match(
            total_score=None,
            criteria=(
                CriterionResult("Tecnologias", None, None, "Sem dados."),
                CriterionResult("Cargo", 0.25, None, "Sem dados."),
            ),
        )
        text = render_markdown_report(ats, match)

        self.assertNotIn("None", text)
        self.assertIn("Nota Geral ATS: n/d", text)
        self.assertIn("Score da Vaga: n/d", text)
        self.assertIn("n/d", text)

    def test_missing_keywords_sorted_by_weight_desc(self) -> None:
        text = render_markdown_report(_sample_ats(), _sample_match())
        section = text.split("## 5. Palavras-chave", 1)[1]
        ausentes = section.split("### Ausentes", 1)[1]

        positions = [ausentes.index(name) for name in ("Terraform", "AWS", "Git")]
        self.assertEqual(positions, sorted(positions))
        self.assertLess(ausentes.index("Terraform"), ausentes.index("AWS"))
        self.assertLess(ausentes.index("AWS"), ausentes.index("Git"))

    def test_pipe_in_explanation_is_escaped(self) -> None:
        ats = _sample_ats(
            rules=(
                _rule(
                    "rende_texto",
                    100,
                    "Texto com pipe | dentro da explicação.",
                ),
            )
        )
        text = render_markdown_report(ats, _sample_match())
        self.assertIn(r"pipe \| dentro", text)

    def test_all_markdown_tables_have_consistent_columns(self) -> None:
        text = render_markdown_report(_sample_ats(), _sample_match())
        for block in _split_table_rows(text):
            counts = {_cell_count(line) for line in block}
            self.assertEqual(
                len(counts),
                1,
                msg=f"tabela com colunas inconsistentes: {block!r}",
            )

    def test_score_breakdown_weights_and_contribution(self) -> None:
        match = _sample_match(
            total_score=67,
            criteria=(
                CriterionResult("Tecnologias", 0.30, 0.80),
                CriterionResult("Cargo", 0.25, 0.60),
                CriterionResult("Nível", 0.20, 1.00),
                CriterionResult("Modalidade", 0.10, 0.50),
                CriterionResult("Localização", 0.10, 0.50),
                CriterionResult("Salário", 0.05, 0.40),
            ),
        )
        text = render_markdown_report(_sample_ats(), match)

        self.assertIn("Score da Vaga: 67/100", text)
        self.assertIn("Tecnologias (stack)", text)
        self.assertIn("Cargo / título", text)
        self.assertIn("Nível / senioridade", text)
        self.assertIn("30%", text)
        self.assertIn("5%", text)
        # 0.30*80 + 0.25*60 + 0.20*100 + 0.10*50 + 0.10*50 + 0.05*40
        self.assertIn("24", text)
        self.assertIn("2", text)

    def test_parser_table_has_every_profile(self) -> None:
        text = render_markdown_report(_sample_ats(), _sample_match())
        section = text.split("## 1. Nota Geral ATS", 1)[1].split("## 2.", 1)[0]
        for parser in (
            "Workday",
            "Greenhouse",
            "Taleo",
            "Lever",
            "iCIMS",
            "Resume Matcher",
            "open-resume",
        ):
            self.assertIn(parser, section)
        self.assertIn("88/100", text)

    def test_writes_file_and_creates_parent_directories(self) -> None:
        out = self.tmp / "data" / "output" / "deep" / "relatorio.md"
        written = write_markdown_report(_sample_ats(), _sample_match(), out)

        self.assertEqual(written, out)
        self.assertTrue(out.is_file())
        raw = out.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        text = raw.decode("utf-8")
        self.assertTrue(text.endswith("\n"))
        self.assertIn("## 1. Nota Geral ATS", text)
        self.assertIn("Nota de Transparência", text)
        self.assertIn("## 5. Palavras-chave", text)

    def test_writer_stamps_timestamp_when_missing(self) -> None:
        out = self.tmp / "relatorio.md"
        write_markdown_report(
            _sample_ats(generated_at=""),
            _sample_match(),
            out,
        )
        text = out.read_text(encoding="utf-8")
        self.assertIn("Gerado em:", text)

    def test_duck_typed_objects_are_rendered(self) -> None:
        ats = SimpleNamespace(
            overall_ats_score=80,
            parser_scores={"Workday": 80, "Greenhouse": 78},
            rules=[
                SimpleNamespace(
                    rule_id="rende_texto",
                    label="Rende texto",
                    score=100,
                    explanation="Texto suficiente.",
                ),
                SimpleNamespace(
                    rule_id="datas_consistentes",
                    score=None,
                    explanation="Data não determinável.",
                ),
            ],
            rules_total=2,
            rules_measurable=1,
            resume="cv.pdf",
            job="vaga.txt",
        )
        match = SimpleNamespace(
            total_score=65,
            criteria_breakdown={
                "Tecnologias": {"weight": 0.30, "score": 0.70},
                "Cargo": {"weight": 0.25, "score": 0.50},
            },
            matched_keywords=["Python", "Docker"],
            missing_keywords=[
                {"keyword": "Terraform", "weight": 4},
                {"keyword": "AWS", "weight": 2},
            ],
        )

        text = render_markdown_report(ats, match)
        self.assertIn("Nota Geral ATS: 80/100", text)
        self.assertIn("Score da Vaga: 65/100", text)
        self.assertIn("Terraform", text)
        self.assertIn("4", text)
        self.assertIn("n/d", text)

    def test_empty_reports_do_not_crash(self) -> None:
        text = render_markdown_report(ATSReport(), MatchResult())
        self.assertEqual(len(re.findall(r"^## ", text, flags=re.MULTILINE)), 5)
        self.assertIn("n/d", text)
        self.assertNotIn("None", text)

    def test_string_notes_are_not_split_into_characters(self) -> None:
        ats = _sample_ats(notes="Uma observação simples sobre o currículo.")
        match = _sample_match(notes="Peso renormalizado entre critérios ativos.")

        text = render_markdown_report(ats, match)
        self.assertIn("- Uma observação simples sobre o currículo.", text)
        self.assertIn("- Peso renormalizado entre critérios ativos.", text)
        self.assertNotIn("- U\n", text)


class TerminalSummaryTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_summary_scores_critical_alert_and_path(self) -> None:
        ats = _sample_ats(
            rules=(
                _rule("check_text_yield", 100, "Texto extraído."),
                _rule("check_contact_in_body", 0, "Nenhum contato válido."),
            ),
            overall_score=70,
            rules_total=2,
            rules_measurable=2,
        )
        summary = render_terminal_summary(ats, _sample_match(), "out.md")

        self.assertIn("Nota Geral ATS: 70/100", summary)
        self.assertIn("Score de Compatibilidade: 72/100", summary)
        self.assertIn("Alertas críticos:", summary)
        self.assertIn("check_contact_in_body", summary)
        self.assertIn("Nenhum contato válido.", summary)
        self.assertIn(
            "Palavras-chave ausentes (top 5): Terraform, AWS, Git",
            summary,
        )
        self.assertIn("Relatório completo: out.md", summary)

    def test_summary_without_criticals_or_missing(self) -> None:
        summary = render_terminal_summary(
            _sample_ats(),
            _sample_match(missing_keywords=()),
        )
        self.assertIn("Alertas críticos: nenhum", summary)
        self.assertIn("Palavras-chave ausentes: nenhuma", summary)

    def test_summary_short_plain_and_safe_for_pipes(self) -> None:
        summary = render_terminal_summary(_sample_ats(), _sample_match(), "out.md")
        lines = summary.splitlines()

        self.assertLess(len(lines), 20)
        self.assertNotIn("\x1b", summary)
        self.assertTrue(summary.endswith("\n"))
        # Não deve carregar o relatório completo; só o resumo.
        self.assertNotIn("## 1. Nota Geral ATS", summary)

    def test_summary_null_scores_render_nd(self) -> None:
        summary = render_terminal_summary(
            _sample_ats(overall_score=None), _sample_match(total_score=None)
        )
        self.assertIn("Nota Geral ATS: n/d/100", summary)
        self.assertIn("Score de Compatibilidade: n/d/100", summary)


class JsonReportTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_json_schema_and_parity(self) -> None:
        payload = json.loads(render_json_report(_sample_ats(), _sample_match()))

        self.assertEqual(payload["schema_version"], "1.0")
        self.assertEqual(payload["ats_parsing"]["overall_score"], 88)
        self.assertEqual(payload["job_match"]["total_score"], 72)
        self.assertEqual(payload["keywords"]["missing"][0], "Terraform")
        self.assertIn("estimativas", payload["transparency_note"])
        self.assertIn("não garantem aprovação", payload["transparency_note"])

    def test_json_null_for_unmeasurable(self) -> None:
        payload = json.loads(render_json_report(_sample_ats(), _sample_match()))
        rules = {rule["id"]: rule for rule in payload["ats_parsing"]["rules"]}
        self.assertIsNone(rules["datas_consistentes"]["score"])
        self.assertEqual(rules["datas_consistentes"]["status"], "n/d")

    def test_json_duck_typed_objects(self) -> None:
        ats = SimpleNamespace(
            overall_score=80,
            parser_scores={"Workday": 80, "Greenhouse": 78},
            rules=(
                _rule("rende_texto", 100, "Texto suficiente."),
                _rule("datas_consistentes", None, "n/d"),
            ),
            rules_total=2,
            rules_measurable=1,
            resume="cv.pdf",
            job="vaga.txt",
        )
        match = SimpleNamespace(
            total_score=65,
            criteria=(
                CriterionResult("Tecnologias", 0.30, 0.70, "ok"),
                CriterionResult("Cargo", 0.25, 0.50, "ok"),
            ),
            matched_keywords=(KeywordItem("Python", 5),),
            missing_keywords=(KeywordItem("Terraform", 4),),
            redistributed_criteria=("Cargo",),
        )

        payload = json.loads(render_json_report(ats, match))
        self.assertEqual(payload["ats_parsing"]["overall_score"], 80)
        self.assertEqual(payload["job_match"]["total_score"], 65)
        self.assertEqual(payload["keywords"]["missing"], ["Terraform"])

    def test_write_json_report_creates_parent_and_is_valid(self) -> None:
        out = self.tmp / "data" / "output" / "relatorio.json"
        written = write_json_report(_sample_ats(), _sample_match(), out)

        self.assertEqual(written, out)
        raw = out.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        self.assertTrue(raw.endswith(b"\n"))
        payload = json.loads(raw)
        self.assertEqual(payload["schema_version"], "1.0")
        self.assertEqual(payload["job_match"]["total_score"], 72)


if __name__ == "__main__":
    unittest.main()

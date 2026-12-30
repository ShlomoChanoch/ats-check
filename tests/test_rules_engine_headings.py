"""Testes unitários da regra F3.3 — detecção bilíngue de cabeçalhos de seção.

Cobertura (US-3.3 / F3.3):

* os dois cenários Gherkin da história (currículo PT com 4 cabeçalhos em
  linhas isoladas → 100; títulos criativos → nota baixa + recomendação);
* pontuação proporcional (25 pontos por seção) em PT e EN;
* sinônimos comuns pedidos na especificação
  (``Experiência Profissional``, ``Formação Acadêmica``,
  ``Work Experience``, ``Technical Skills`` etc.);
* exigência de linha própria (falsos positivos no meio de parágrafos e em
  linhas compostas);
* tolerância a formatação leve (Markdown, negrito, bullets, numeração,
  pontuação final) sem aceitar texto acrescentado ao cabeçalho;
* isolamento de idioma (``--lang pt`` não aceita ``Experience`` e vice-versa).
"""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rules_engine import (
    HEADING_CATEGORIES,
    HEADING_CATEGORY_LABELS,
    RuleResult,
    check_standard_headings,
)
from src import cli
from src.config_loader import load_parsers_config

# O avaliador e a config devem vir do mesmo pacote: misturar o módulo
# top-level ``rules_engine`` com ``src.config_loader`` cria duas classes
# ``ParsersConfig`` e o isinstance rejeita a config (TypeError).
from src.rules_engine import evaluate_ats_rules

PT_STANDARD = {
    "resumo": "Resumo",
    "experiencia": "Experiência",
    "formacao": "Formação",
    "habilidades": "Habilidades",
}

EN_STANDARD = {
    "resumo": "Summary",
    "experiencia": "Experience",
    "formacao": "Education",
    "habilidades": "Skills",
}


def _resume_pt(
    headings: dict[str, str] | None = None, body: str = "Conteúdo do currículo.\n"
) -> str:
    """Monta um currículo PT com os cabeçalhos informados (padrão: todos)."""
    if headings is None:
        headings = dict(PT_STANDARD)
    return "".join(
        f"{headings[category]}\n{body}\n"
        for category in HEADING_CATEGORIES
        if category in headings
    )


def _resume_en(
    headings: dict[str, str] | None = None, body: str = "Resume content.\n"
) -> str:
    """Monta um currículo EN com os cabeçalhos informados (padrão: todos)."""
    if headings is None:
        headings = dict(EN_STANDARD)
    return "".join(
        f"{headings[category]}\n{body}\n"
        for category in HEADING_CATEGORIES
        if category in headings
    )


class StandardHeadingsGherkinScenarios(unittest.TestCase):
    """Os dois cenários descritos na história de usuário."""

    def test_pt_standard_headings_in_own_lines_return_100(self):
        text = _resume_pt()

        result = check_standard_headings(text, "pt")

        self.assertEqual(result.rule_id, "cabecalhos_reconheciveis")
        self.assertEqual(result.label, "Cabeçalhos reconhecíveis")
        self.assertEqual(result.score, 100)
        self.assertEqual(result.status, "ok")
        self.assertEqual(
            result.found,
            (
                "Resumo/Summary",
                "Experiência/Experience",
                "Formação/Education",
                "Habilidades/Skills",
            ),
        )
        self.assertEqual(result.missing, ())
        self.assertIn("4 de 4", result.explanation)
        self.assertIn("Nota 100", result.explanation)

    def test_pt_standard_headings_without_body_text_still_return_100(self):
        text = "Resumo\nExperiência\nFormação\nHabilidades"

        result = check_standard_headings(text, "pt")

        self.assertEqual(result.score, 100)
        self.assertEqual(len(result.found), 4)
        self.assertEqual(result.missing, ())

    def test_creative_titles_return_low_score_and_recommendation(self):
        text = (
            "Minha Jornada\n"
            "Comecei a programar com 12 anos.\n\n"
            "O que eu sei fazer\n"
            "Python e SQL.\n\n"
            "Um caminho que segui\n"
            "Empresas e projetos.\n\n"
            "Fases da vida\n"
            "Estudos e primeiros empregos.\n"
        )

        result = check_standard_headings(text, "pt")

        self.assertEqual(result.score, 0)
        self.assertEqual(result.status, "alerta")
        self.assertEqual(result.found, ())
        self.assertEqual(len(result.missing), 4)
        self.assertIn("Recomenda o uso de cabeçalhos convencionais", result.explanation)
        self.assertIn("linha própria", result.explanation)

    def test_creative_titles_in_english_also_score_low(self):
        text = "My Journey\nWhat I can do\nA path I followed\nPhases of life\n"

        result = check_standard_headings(text, "en")

        self.assertEqual(result.score, 0)
        self.assertIn("Recomenda", result.explanation)


class StandardHeadingsScoring(unittest.TestCase):
    """Nota = 25 pontos por seção encontrada (0, 25, 50, 75 ou 100)."""

    def test_each_section_alone_scores_25(self):
        for category in HEADING_CATEGORIES:
            with self.subTest(category=category):
                result = check_standard_headings(
                    _resume_pt({category: PT_STANDARD[category]}), "pt"
                )

                self.assertEqual(result.score, 25)
                self.assertEqual(len(result.found), 1)
                self.assertEqual(len(result.missing), 3)

    def test_each_section_alone_scores_25_in_english(self):
        for category in HEADING_CATEGORIES:
            with self.subTest(category=category):
                result = check_standard_headings(
                    _resume_en({category: EN_STANDARD[category]}), "en"
                )

                self.assertEqual(result.score, 25)
                self.assertEqual(len(result.found), 1)
                self.assertEqual(len(result.missing), 3)

    def test_two_sections_score_50_and_three_score_75(self):
        two = _resume_pt({"resumo": "Resumo", "experiencia": "Experiência"})
        three = _resume_pt(
            {
                "resumo": "Resumo",
                "experiencia": "Experiência",
                "formacao": "Formação",
            }
        )

        self.assertEqual(check_standard_headings(two, "pt").score, 50)
        self.assertEqual(check_standard_headings(three, "pt").score, 75)

    def test_found_and_missing_are_reported_in_canonical_order(self):
        result = check_standard_headings(
            "Formação\nHabilidades\nExperiência\nResumo", "pt"
        )

        self.assertEqual(
            result.found,
            (
                "Resumo/Summary",
                "Experiência/Experience",
                "Formação/Education",
                "Habilidades/Skills",
            ),
        )
        self.assertEqual(result.missing, ())

        partial = check_standard_headings("Experiência\nHabilidades", "pt")

        self.assertEqual(
            partial.found,
            ("Experiência/Experience", "Habilidades/Skills"),
        )
        self.assertEqual(
            partial.missing,
            ("Resumo/Summary", "Formação/Education"),
        )

    def test_score_is_integer_and_within_0_100(self):
        for text in (
            "",
            "Resumo",
            "Resumo\nExperiência",
            _resume_pt(),
            "Minha Jornada",
        ):
            with self.subTest(text=text[:30]):
                score = check_standard_headings(text, "pt").score

                self.assertIsInstance(score, int)
                self.assertGreaterEqual(score, 0)
                self.assertLessEqual(score, 100)

    def test_repeated_heading_counts_once(self):
        text = "Resumo\nResumo\nResumo\nExperiência\nFormação\nHabilidades"

        result = check_standard_headings(text, "pt")

        self.assertEqual(result.score, 100)
        self.assertEqual(len(result.found), 4)

    def test_result_is_deterministic(self):
        text = _resume_pt()

        first = check_standard_headings(text, "pt")
        second = check_standard_headings(text, "pt")
        self.assertEqual(first, second)


class StandardHeadingsSynonyms(unittest.TestCase):
    """Cobertura de sinônimos comuns em PT e EN (qualidade pedida na spec)."""

    def test_pt_synonyms_score_100(self):
        text = (
            "Resumo Profissional\n"
            "Experiência Profissional\n"
            "Formação Acadêmica\n"
            "Habilidades Técnicas\n"
        )

        result = check_standard_headings(text, "pt")

        self.assertEqual(result.score, 100)
        self.assertEqual(len(result.found), 4)

    def test_more_pt_synonyms_are_recognized(self):
        text = (
            "Perfil Profissional\n"
            "Histórico de Experiência\n"
            "Educação Acadêmica\n"
            "Competências Técnicas\n"
        )

        result = check_standard_headings(text, "pt")

        self.assertEqual(result.score, 100)

    def test_en_synonyms_score_100(self):
        text = (
            "Professional Summary\n"
            "Work Experience\n"
            "Education and Training\n"
            "Technical Skills\n"
        )

        result = check_standard_headings(text, "en")

        self.assertEqual(result.score, 100)
        self.assertEqual(len(result.found), 4)

    def test_more_en_synonyms_are_recognized(self):
        text = (
            "Professional Profile\n"
            "Professional Experience\n"
            "Academic Background\n"
            "Core Competencies\n"
        )

        result = check_standard_headings(text, "en")

        self.assertEqual(result.score, 100)

    def test_short_synonyms_are_recognized(self):
        text = "Perfil\nExperience\nEducação\nKey Skills\n"

        result = check_standard_headings(text, "pt")

        # "Experience" e "Key Skills" são EN, então só 2 de 4 em PT.
        self.assertEqual(result.score, 50)
        self.assertEqual(len(result.found), 2)

    def test_synonyms_require_the_whole_line(self):
        text = (
            "Experiência Profissional em Python, 2020-2022\n"
            "Formação Acadêmica em Computação\n"
        )

        result = check_standard_headings(text, "pt")

        self.assertEqual(result.score, 0)
        self.assertEqual(result.found, ())


class StandardHeadingsFormatting(unittest.TestCase):
    """Cabeçalhos com formatação leve de linha ainda são reconhecidos."""

    def test_markdown_headings(self):
        text = "## Resumo\n### Experiência\n#### Formação\n##### Habilidades\n"

        self.assertEqual(check_standard_headings(text, "pt").score, 100)

    def test_bold_italic_and_triple_markup(self):
        text = "**Resumo**\n__Experiência__\n`Formação`\n***Habilidades***\n*Resumo itálico*\n"

        # A última linha é um cabeçalho em itálico; o teste isolado abaixo
        # cobre esse caso com um único bloco para não mascarar falhas.
        result = check_standard_headings(text, "pt")
        self.assertEqual(result.score, 100)

    def test_italic_heading_alone(self):
        self.assertEqual(check_standard_headings("*Resumo*", "pt").score, 25)

    def test_bold_with_trailing_punctuation(self):
        text = "**Resumo.**\n**Experiência!**\n**Formação?**\n**Habilidades:**\n"

        self.assertEqual(check_standard_headings(text, "pt").score, 100)

    def test_bullets(self):
        text = "- Resumo\n* Experiência\n• Formação\n· Habilidades\n"

        self.assertEqual(check_standard_headings(text, "pt").score, 100)

    def test_numbered_headings(self):
        text = "1. Resumo\n2) Experiência\n3. Formação\n4) Habilidades\n"

        self.assertEqual(check_standard_headings(text, "pt").score, 100)

    def test_mixed_markup_numbering_and_bold(self):
        text = (
            "1. **Resumo**\n2. **Experiência**\n3. **Formação**\n4. **Habilidades**\n"
        )

        self.assertEqual(check_standard_headings(text, "pt").score, 100)

    def test_case_and_whitespace_insensitive(self):
        text = "  RESUMO  \n\texperiência\t\n   FORMACAO   \n\nHABILIDADES\n"

        self.assertEqual(check_standard_headings(text, "pt").score, 100)

    def test_trailing_punctuation_is_ignored(self):
        text = "Resumo.\nExperiência!\nFormação?\nHabilidades:\n"

        self.assertEqual(check_standard_headings(text, "pt").score, 100)

    def test_crlf_line_endings(self):
        text = "Resumo\r\nExperiência\r\nFormação\r\nHabilidades\r\n"

        self.assertEqual(check_standard_headings(text, "pt").score, 100)

    def test_heading_with_trailing_text_is_not_a_heading(self):
        text = (
            "Resumo: profissional com 10 anos de experiência\n"
            "Experiência — 2020-2022\n"
            "Formação em Computação\n"
            "Habilidades: Python, SQL\n"
        )

        result = check_standard_headings(text, "pt")

        self.assertEqual(result.score, 0)
        self.assertEqual(result.found, ())


class StandardHeadingsFalsePositives(unittest.TestCase):
    """Termo presente no meio de uma frase ou em linha composta não conta."""

    def test_heading_word_inside_paragraph_is_not_a_heading(self):
        text = (
            "O Resumo do currículo descreve a trajetória profissional do candidato.\n"
            "A Experiência inclui papéis de liderança em projetos grandes.\n"
            "A Formação inclui cursos de extensão.\n"
            "As Habilidades incluem comunicação e trabalho em equipe.\n"
        )

        result = check_standard_headings(text, "pt")

        self.assertEqual(result.score, 0)
        self.assertEqual(result.found, ())

    def test_compound_line_with_extra_text_is_not_a_heading(self):
        text = "Minha Jornada\nO que eu sei fazer\nHabilidades e Competências\nResumo | Dados\n"

        result = check_standard_headings(text, "pt")

        self.assertEqual(result.score, 0)
        self.assertEqual(result.found, ())

    def test_heading_inside_table_row_is_not_a_heading(self):
        text = "Resumo | Dados | Observações\nExperiência | Empresa | 2020-2022\n"

        result = check_standard_headings(text, "pt")

        self.assertEqual(result.score, 0)
        self.assertEqual(result.found, ())

    def test_partial_match_in_long_line_is_not_a_heading(self):
        text = "Este currículo tem um Summary e também uma Work Experience section.\n"

        result = check_standard_headings(text, "en")

        self.assertEqual(result.score, 0)
        self.assertEqual(result.found, ())


class StandardHeadingsLanguageIsolation(unittest.TestCase):
    """``lang`` controla quais sinônimos valem (a regra é bilíngue, não mista)."""

    def test_portuguese_headings_with_lang_en_score_zero(self):
        text = "Resumo\nExperiência\nFormação\nHabilidades\n"

        result = check_standard_headings(text, "en")

        self.assertEqual(result.score, 0)
        self.assertEqual(result.found, ())

    def test_english_headings_with_lang_pt_score_zero(self):
        text = (
            "Professional Summary\n"
            "Work Experience\n"
            "Academic Background\n"
            "Core Competencies\n"
        )

        result = check_standard_headings(text, "pt")

        self.assertEqual(result.score, 0)
        self.assertEqual(result.found, ())

    def test_mixed_document_only_counts_the_configured_language(self):
        text = "Resumo\nWork Experience\nFormação\nTechnical Skills\n"

        result = check_standard_headings(text, "pt")

        self.assertEqual(result.score, 50)
        self.assertEqual(
            result.found,
            ("Resumo/Summary", "Formação/Education"),
        )

    def test_language_variants_are_accepted(self):
        text = _resume_pt()

        self.assertEqual(check_standard_headings(text, "pt-BR").score, 100)
        self.assertEqual(check_standard_headings(text, "PT").score, 100)
        self.assertEqual(check_standard_headings(_resume_en(), "en-US").score, 100)
        self.assertEqual(check_standard_headings(_resume_en(), "EN").score, 100)

    def test_invalid_language_raises_value_error(self):
        text = _resume_pt()

        for lang in ("es", "fr", "de", "", "   ", "ja-JP"):
            with self.subTest(lang=lang), self.assertRaises(ValueError):
                check_standard_headings(text, lang)

    def test_non_string_language_raises_value_error(self):
        for lang in (None, 1, ["pt"]):
            with self.subTest(lang=lang), self.assertRaises(ValueError):
                check_standard_headings(_resume_pt(), lang)


class StandardHeadingsEmptyInput(unittest.TestCase):
    """Texto vazio ou ausente retorna nota 0 e todas as seções ausentes."""

    def test_empty_text_scores_zero_and_lists_all_missing(self):
        result = check_standard_headings("", "pt")

        self.assertEqual(result.score, 0)
        self.assertEqual(result.status, "alerta")
        self.assertEqual(result.found, ())
        self.assertEqual(len(result.missing), 4)

    def test_whitespace_only_text_scores_zero(self):
        result = check_standard_headings(" \n\t\n", "en")

        self.assertEqual(result.score, 0)
        self.assertEqual(result.found, ())

    def test_none_text_scores_zero(self):
        result = check_standard_headings(None, "pt")  # type: ignore[arg-type]

        self.assertEqual(result.score, 0)
        self.assertEqual(result.found, ())


class StandardHeadingsResultContract(unittest.TestCase):
    """Contrato do RuleResult usado pelo relatório (F3.6)."""

    def test_rule_identity_and_labels(self):
        result = check_standard_headings(_resume_pt(), "pt")

        self.assertIsInstance(result, RuleResult)
        self.assertEqual(result.id, "cabecalhos_reconheciveis")
        self.assertEqual(result.label, "Cabeçalhos reconhecíveis")
        self.assertEqual(
            result.found, tuple(HEADING_CATEGORY_LABELS[c] for c in HEADING_CATEGORIES)
        )
        self.assertEqual(result.missing, ())

    def test_explanation_lists_found_and_missing_headings(self):
        result = check_standard_headings("Resumo\nExperiência", "pt")

        self.assertIn("Encontradas:", result.explanation)
        self.assertIn("Ausentes:", result.explanation)
        self.assertIn("Resumo/Summary", result.explanation)
        self.assertIn("Formação/Education", result.explanation)

    def test_no_recommendation_when_perfect(self):
        result = check_standard_headings(_resume_pt(), "pt")

        self.assertNotIn("Recomenda", result.explanation)


class StandardHeadingsCliWiring(unittest.TestCase):
    """Interface da spec: ``--lang [pt|en]`` chega à regra e muda a nota.

    Sem esta cobertura, a regra podia estar correta em unidade e desconectada
    da CLI (ou ignorada por ``--lang``), falhando apenas em uso real.
    """

    CV_PT = (
        "Resumo\nProfissional com experiencia.\n\n"
        "Experiencia\nEngenheiro na Empresa X.\n\n"
        "Formacao\nCiencia da Computacao.\n\n"
        "Habilidades\nPython e SQL.\n"
    )

    CV_EN = (
        "Summary\nEngineer with experience.\n\n"
        "Work Experience\nSenior Engineer at Example Corp.\n\n"
        "Education\nComputer Science.\n\n"
        "Technical Skills\nPython, SQL and Docker.\n"
    )

    def _run_cli(self, cv_text: str, lang: str) -> tuple[int, str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            cv = Path(tmp) / "cv.txt"
            job = Path(tmp) / "job.txt"
            cv.write_text(cv_text, encoding="utf-8")
            job.write_text("Vaga de teste: engenheiro de software.\n", encoding="utf-8")

            out, err = io.StringIO(), io.StringIO()
            with (
                mock.patch.object(sys, "stdout", out),
                mock.patch.object(sys, "stderr", err),
            ):
                code = cli.main(
                    ["--resume", str(cv), "--job", str(job), "--lang", lang]
                )
            return code, out.getvalue(), err.getvalue()

    @staticmethod
    def _heading_line(output: str) -> str:
        return next(
            (
                line
                for line in output.splitlines()
                if "cabecalhos_reconheciveis" in line
            ),
            "",
        )

    def test_cli_lang_pt_scores_100_with_standard_headings(self):
        code, out, err = self._run_cli(self.CV_PT, "pt")

        self.assertEqual(code, 0)
        self.assertIn("Aviso:", err)
        line = self._heading_line(out)
        self.assertIn("4 de 4", line)
        self.assertIn("Nota 100", line)
        self.assertIn("(idioma pt)", line)

    def test_cli_lang_en_scores_zero_for_portuguese_headings(self):
        code, out, err = self._run_cli(self.CV_PT, "en")

        self.assertEqual(code, 0)
        self.assertIn("Aviso:", err)
        line = self._heading_line(out)
        self.assertIn("0 de 4", line)
        self.assertIn("Recomenda o uso de cabeçalhos convencionais", line)

    def test_cli_lang_en_scores_100_with_english_headings(self):
        code, out, err = self._run_cli(self.CV_EN, "en")

        self.assertEqual(code, 0)
        self.assertIn("Aviso:", err)
        line = self._heading_line(out)
        self.assertIn("4 de 4", line)
        self.assertIn("Nota 100", line)
        self.assertIn("(idioma en)", line)

    def test_cli_lang_defaults_to_pt(self):
        # Sem --lang, a CLI usa pt: o currículo PT deve ser reconhecido.
        with tempfile.TemporaryDirectory() as tmp:
            cv = Path(tmp) / "cv.txt"
            job = Path(tmp) / "job.txt"
            cv.write_text(self.CV_PT, encoding="utf-8")
            job.write_text("Vaga de teste.\n", encoding="utf-8")

            out, err = io.StringIO(), io.StringIO()
            with (
                mock.patch.object(sys, "stdout", out),
                mock.patch.object(sys, "stderr", err),
            ):
                code = cli.main(["--resume", str(cv), "--job", str(job)])

        self.assertEqual(code, 0)
        self.assertIn("Aviso:", err.getvalue())
        line = self._heading_line(out.getvalue())
        self.assertIn("4 de 4", line)
        self.assertIn("(idioma pt)", line)


class StandardHeadingsEvaluatorWiring(unittest.TestCase):
    """A API pública ``evaluate_ats_rules(doc, config, lang)`` propaga o idioma.

    Cobre o contrato de US-3.6: quem chama o avaliador (não só a CLI) deve
    receber a nota da regra compatível com o idioma informado.
    """

    class _Doc:
        def __init__(self, text: str) -> None:
            self.normalized_text = text
            self.raw_text = text
            self.metadata = {}
            self.source_type = "txt"

    def _heading_rule(self, report) -> RuleResult:
        return next(
            rule for rule in report.rules if rule.rule_id == "cabecalhos_reconheciveis"
        )

    def test_evaluator_pt_scores_100_for_portuguese_headings(self):
        report = evaluate_ats_rules(
            self._Doc(_resume_pt()), load_parsers_config(), "pt"
        )

        self.assertEqual(self._heading_rule(report).score, 100)

    def test_evaluator_en_scores_zero_for_portuguese_headings(self):
        report = evaluate_ats_rules(
            self._Doc(_resume_pt()), load_parsers_config(), "en"
        )

        self.assertEqual(self._heading_rule(report).score, 0)
        self.assertEqual(self._heading_rule(report).found, ())

    def test_evaluator_accepts_language_variants(self):
        for lang in ("pt-BR", "PT", "en-US", "EN"):
            with self.subTest(lang=lang):
                text = _resume_pt() if lang.lower().startswith("pt") else _resume_en()
                report = evaluate_ats_rules(
                    self._Doc(text), load_parsers_config(), lang
                )
                self.assertEqual(self._heading_rule(report).score, 100)


if __name__ == "__main__":
    unittest.main()

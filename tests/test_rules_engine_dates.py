"""Testes unitários da regra de consistência de formatos de data (US-3.5 / F3.5).

Contrato implementado em ``src/rules_engine.py``: ``check_date_consistency``
classifica cada data por família de formato (``MM/AAAA``, ``MM/AA``,
``DD/MM/AAAA``, ``DD/MM/AA``, ``AAAA-MM``, ``MMM AAAA``, ``MMM AA``) e dá
nota 100 com uma família, 60 com duas e 30 com três ou mais. Sem data
reconhecida o resultado é ``n/d`` (``score=None``).
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config_loader import load_parsers_config
from rules_engine import (
    SCORE_THREE_OR_MORE_FAMILIES,
    SCORE_TWO_FAMILIES,
    check_date_consistency,
    evaluate_ats_rules,
)


class DateConsistencyScoringTests(unittest.TestCase):
    def test_single_family_mm_aaaa_returns_100(self):
        # Cenário do Gherkin: só "MM/AAAA".
        text = "01/2021 - 06/2023\n07/2023 - 12/2025\n"

        result = check_date_consistency(text)

        self.assertEqual(result.score, 100)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.rule_id, "check_date_consistency")
        self.assertEqual(result.label, "Datas consistentes")
        self.assertIn("1 família de data", result.explanation)
        self.assertIn("MM/AAAA", result.explanation)
        self.assertIn("nota 100", result.explanation)

    def test_single_family_explanation_reports_occurrence_count(self):
        result = check_date_consistency("01/2021 - 06/2023 e 07/2023 - 12/2025")

        self.assertEqual(result.score, 100)
        self.assertIn("MM/AAAA (4)", result.explanation)

    def test_two_families_slash_and_mon_2digit_returns_60(self):
        # Cenário do Gherkin: "01/2022" versus "Jan 22".
        result = check_date_consistency("01/2022 em uma experiência e Jan 22 em outra")

        self.assertEqual(result.score, 60)
        self.assertEqual(result.score, SCORE_TWO_FAMILIES)
        self.assertEqual(result.status, "atencao")
        self.assertIn("2 formatos de data misturados", result.explanation)
        self.assertIn("MM/AAAA", result.explanation)
        self.assertIn("MMM AA", result.explanation)
        self.assertIn("nota 60", result.explanation)

    def test_two_families_slash_and_long_month_pt_returns_60(self):
        # Cenário do Gherkin: "01/2022" versus "Março de 2024".
        result = check_date_consistency(
            "01/2022 na experiência e Março de 2024 na formação"
        )

        self.assertEqual(result.score, 60)
        self.assertIn("MM/AAAA", result.explanation)
        self.assertIn("MMM AAAA", result.explanation)

    def test_three_families_returns_30(self):
        result = check_date_consistency("01/2022, Jan 22 e 2023-05 no mesmo currículo")

        self.assertEqual(result.score, 30)
        self.assertEqual(result.score, SCORE_THREE_OR_MORE_FAMILIES)
        self.assertEqual(result.status, "alerta")
        self.assertIn("3 formatos de data", result.explanation)

    def test_four_or_more_families_stays_at_30(self):
        text = "01/2022, Jan 22, 2023-05 e 01/01/2021"

        result = check_date_consistency(text)

        self.assertEqual(result.score, 30)
        self.assertLessEqual(result.score, 30)
        self.assertIn("4 formatos de data", result.explanation)

    def test_two_digit_year_slash_is_its_own_family(self):
        result = check_date_consistency("01/22 e 01/2022")

        self.assertEqual(result.score, 60)
        self.assertIn("MM/AA", result.explanation)
        self.assertIn("MM/AAAA", result.explanation)

    def test_iso_year_month_is_single_family(self):
        result = check_date_consistency("2021-01, 2021-02 e 2021-03-15")

        self.assertEqual(result.score, 100)
        self.assertIn("AAAA-MM", result.explanation)

    def test_full_slash_dates_are_single_family(self):
        result = check_date_consistency("01/01/2021 e 15/03/2022")

        self.assertEqual(result.score, 100)
        self.assertIn("DD/MM/AAAA", result.explanation)

    def test_full_slash_date_is_not_split_into_month_year(self):
        # Regressão: "01/01/2021" não pode gerar um "MM/AAAA" interno.
        result = check_date_consistency("01/01/2021 e 15/03/2022")

        self.assertEqual(result.score, 100)
        self.assertIn("DD/MM/AAAA (2)", result.explanation)

    def test_pt_and_en_abbreviations_are_same_family(self):
        result = check_date_consistency("Fev 2022 e Mar 2023 e Abr 2024")

        self.assertEqual(result.score, 100)
        self.assertIn("MMM AAAA", result.explanation)

    def test_pt_and_en_long_month_names_are_same_family(self):
        result = check_date_consistency("Maio de 2022 e May 2023 e Junho de 2024")

        self.assertEqual(result.score, 100)
        self.assertIn("MMM AAAA", result.explanation)

    def test_month_abbreviation_with_dot(self):
        result = check_date_consistency("Jan. 2022 e Fev. 2023")

        self.assertEqual(result.score, 100)
        self.assertIn("MMM AAAA", result.explanation)

    def test_mon_2digit_pt_and_en_are_same_family(self):
        result = check_date_consistency("Jan 22 e Fev 22 e Mar 23")

        self.assertEqual(result.score, 100)
        self.assertIn("MMM AA", result.explanation)

    def test_atual_and_present_do_not_break_the_pattern(self):
        result = check_date_consistency(
            "01/2021 - Atual\n07/2023 - Present\n01/2020 - Presente\n"
        )

        self.assertEqual(result.score, 100)
        self.assertIn("1 família de data", result.explanation)
        self.assertIn("MM/AAAA (3)", result.explanation)

    def test_terminology_alone_is_not_a_date(self):
        result = check_date_consistency("Atual / Present / Presente\n")

        self.assertIsNone(result.score)
        self.assertEqual(result.status, "n/d")

    def test_atual_does_not_add_a_family_to_a_mix(self):
        # "Atual" é termo de vigência, não data: com dois formatos reais a
        # nota deve ser 60, não 30 (o termo não cria um terceiro padrão).
        result = check_date_consistency("01/2021 - Atual e Jan 22")

        self.assertEqual(result.score, 60)
        self.assertEqual(result.score, SCORE_TWO_FAMILIES)
        self.assertIn("2 formatos de data misturados", result.explanation)
        self.assertIn("MM/AAAA (1)", result.explanation)
        self.assertIn("MMM AA (1)", result.explanation)
        self.assertNotIn("3 formatos", result.explanation)

    def test_atual_with_three_formats_still_scores_30(self):
        result = check_date_consistency("01/2021 - Atual, Jan 22 e 2023-05")

        self.assertEqual(result.score, 30)
        self.assertIn("3 formatos de data", result.explanation)

    def test_iso_year_month_vs_month_name_is_two_families(self):
        result = check_date_consistency("Jan 2022 e 2022-01")

        self.assertEqual(result.score, 60)
        self.assertIn("MMM AAAA", result.explanation)
        self.assertIn("AAAA-MM", result.explanation)

    def test_two_digit_and_four_digit_month_year_are_two_families(self):
        result = check_date_consistency("Jan 22 e Jan 2022")

        self.assertEqual(result.score, 60)
        self.assertIn("MMM AA", result.explanation)
        self.assertIn("MMM AAAA", result.explanation)

    def test_day_month_year_vs_month_year_are_two_families(self):
        result = check_date_consistency("01/01/2021 e 01/2022")

        self.assertEqual(result.score, 60)
        self.assertIn("DD/MM/AAAA", result.explanation)
        self.assertIn("MM/AAAA", result.explanation)

    def test_bare_year_does_not_create_a_family(self):
        # Um ano solto ("conclusão em 2020") não é data e não deve ser
        # contado como um segundo formato de data.
        result = check_date_consistency("Conclusão em 2020 e 01/2022 a 06/2024")

        self.assertEqual(result.score, 100)
        self.assertIn("MM/AAAA (2)", result.explanation)


class DateConsistencyNoDatesTests(unittest.TestCase):
    def test_no_dates_returns_nd(self):
        result = check_date_consistency("Python, Django, SQL e automação de processos.")

        self.assertIsNone(result.score)
        self.assertEqual(result.status, "n/d")
        self.assertTrue(result.explanation.startswith("n/d"))
        self.assertIn("nenhuma data reconhecida", result.explanation)

    def test_empty_text_returns_nd(self):
        self.assertIsNone(check_date_consistency("").score)

    def test_bare_year_is_not_a_date(self):
        # Um ano solto não é data e não deve criar família.
        result = check_date_consistency("Ciência da Computação, conclusão em 2020.")

        self.assertIsNone(result.score)
        self.assertEqual(result.status, "n/d")

    def test_invalid_type_raises_type_error(self):
        with self.assertRaises(TypeError):
            check_date_consistency(None)  # type: ignore[arg-type]


class DateConsistencyHygieneTests(unittest.TestCase):
    def test_result_score_is_int(self):
        self.assertIsInstance(check_date_consistency("01/2021").score, int)

    def test_scores_are_within_range(self):
        for text in ("01/2021", "01/2021 e Jan 22", "01/2021, Jan 22, 2023-05"):
            score = check_date_consistency(text).score
            self.assertIsNotNone(score)
            self.assertGreaterEqual(score, 0)
            self.assertLessEqual(score, 100)

    def test_result_is_deterministic(self):
        text = "01/2022, Jan 22 e 2023-05"

        first = check_date_consistency(text)
        second = check_date_consistency(text)
        self.assertEqual(first, second)

    def test_explanation_is_stable_regardless_of_input_order(self):
        first = check_date_consistency("01/2022 e Jan 22")
        second = check_date_consistency("Jan 22 e 01/2022")

        self.assertEqual(first.score, second.score)
        self.assertEqual(first.explanation, second.explanation)


class DateConsistencyIntegrationTests(unittest.TestCase):
    """A regra entra na agregação e na nota por parser (US-3.6)."""

    class _Doc:
        def __init__(self, text: str) -> None:
            self.normalized_text = text
            self.raw_text = text
            self.metadata = {}
            self.source_type = "pdf"

    def setUp(self) -> None:
        self.config = load_parsers_config()

    def _doc(self, extra: str) -> _Doc:
        text = (
            "Resumo\n"
            "Candidato com experiência em engenharia de software, automação "
            "de processos e análise de dados. " * 12 + "\nExperiência\n"
            "Engenheiro de software em uma empresa de tecnologia, com foco "
            "em automação, testes e integrações. " * 8 + "\nFormação\n"
            "Ciência da Computação, universidade, conclusão em 2020. " * 6
        )
        return self._Doc(text + extra)

    def _date_rule(self, report):
        return next(
            rule for rule in report.rules if rule.rule_id == "check_date_consistency"
        )

    def test_default_results_include_the_date_rule(self):
        report = evaluate_ats_rules(self._doc(""), self.config, "pt")

        # A contagem total de regras cresce conforme outras regras são
        # implementadas; o que importa aqui é que a regra de datas esteja
        # presente e avaliada (n/d quando não há datas).
        self.assertEqual(report.rules_total, len(report.rules))
        self.assertGreaterEqual(report.rules_total, 5)
        date_rule = self._date_rule(report)
        self.assertIsNone(date_rule.score)
        self.assertEqual(date_rule.status, "n/d")

    def test_mixed_dates_are_reported_and_weighted(self):
        report = evaluate_ats_rules(
            self._doc("01/2022 e Jan 22 na experiência.\n"), self.config, "pt"
        )

        date_rule = self._date_rule(report)
        self.assertEqual(date_rule.score, 60)
        self.assertIn("2 formatos de data misturados", date_rule.explanation)
        # A regra entra na média das mensuráveis (n/d não conta como zero).
        measurable = [rule.score for rule in report.rules if rule.score is not None]
        expected = round(sum(measurable) / len(measurable))
        self.assertEqual(report.overall_score, expected)
        # A contagem de regras mensuráveis acompanha a lista real; o número
        # absoluto muda se outras regras forem adicionadas/removidas.
        self.assertEqual(report.rules_measurable, len(measurable))
        self.assertIn(date_rule.score, measurable)

    def test_consistent_dates_raise_the_rule_to_100(self):
        report = evaluate_ats_rules(
            self._doc("01/2022 a 06/2024 na experiência.\n"), self.config, "pt"
        )

        self.assertEqual(self._date_rule(report).score, 100)
        self.assertIn("formato consistente", self._date_rule(report).explanation)

    def test_parser_weights_use_the_canonical_rule_key(self):
        # O alias check_date_consistency -> datas_consistentes faz a regra
        # casar com o peso em config/parsers.yaml (senão seria ignorada).
        from rules_engine import calculate_parser_scores, canonical_rule_id

        self.assertEqual(
            canonical_rule_id("check_date_consistency"), "datas_consistentes"
        )
        scores = calculate_parser_scores(
            [check_date_consistency("01/2022 e Jan 22")], self.config
        )
        # Com uma única regra mensurável, o peso é renormalizado e a nota é 60.
        self.assertEqual(scores["Workday"], 60)
        self.assertEqual(scores["Greenhouse"], 60)


if __name__ == "__main__":
    unittest.main()

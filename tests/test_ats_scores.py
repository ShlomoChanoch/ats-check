"""Testes unitários da nota geral e das notas por parser (US-3.6 / F3.6).

Cobrem o contrato central: regras ``n/d`` (``score=None``) NÃO contam como zero
nem reduzem o denominador — os pesos de cada perfil são renormalizados apenas
entre as regras mensuráveis — e a nota geral é a média das regras avaliáveis.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config_loader import (
    ParserProfile,
    ParsersConfig,
    load_parsers_config,
    normalize_weights,
)
from report import ATSReport, MatchResult, render_markdown_report
from rules_engine import (
    RuleResult,
    calculate_overall_score,
    calculate_parser_scores,
    canonical_rule_id,
    evaluate_ats_rules,
)


def make_rule(rule_id: str, score: int | None) -> RuleResult:
    """Constrói um ``RuleResult`` mínimo com explicação vazia."""
    return RuleResult(
        rule_id=rule_id,
        label=rule_id,
        score=score,
        explanation="",
    )


def make_config(
    weights_by_parser: dict[str, dict[str, float]],
) -> ParsersConfig:
    """Monta um ``ParsersConfig`` a partir de pesos crus (normalizados)."""
    parsers = {
        name: ParserProfile(
            name=name,
            weights=normalize_weights(weights),
        )
        for name, weights in weights_by_parser.items()
    }
    return ParsersConfig(parsers=parsers)


# Matriz de teste com um peso bem alto para a regra ``uma_coluna_so``, que em
# vários cenários vem como ``n/d``: é a prova de que a renormalização ocorre.
def _build_test_config() -> ParsersConfig:
    return make_config(
        {
            "Workday": {
                "rende_texto": 10,
                "uma_coluna_so": 60,
                "sem_tabela_caixa_texto": 10,
                "cabecalhos_reconheciveis": 10,
                "contato_no_corpo": 5,
                "datas_consistentes": 5,
            },
            "Greenhouse": {
                "rende_texto": 1,
                "uma_coluna_so": 1,
                "sem_tabela_caixa_texto": 1,
                "cabecalhos_reconheciveis": 1,
                "contato_no_corpo": 1,
                "datas_consistentes": 1,
            },
        }
    )


# Cinco regras mensuráveis e uma n/d, conforme o cenário da história.
SCENARIO_RESULTS = [
    make_rule("rende_texto", 100),
    make_rule("uma_coluna_so", None),
    make_rule("sem_tabela_caixa_texto", 80),
    make_rule("cabecalhos_reconheciveis", 70),
    make_rule("contato_no_corpo", 60),
    make_rule("datas_consistentes", 50),
]


class CanonicalRuleIdTests(unittest.TestCase):
    def test_alias_maps_text_yield_to_rende_texto(self):
        self.assertEqual(canonical_rule_id("check_text_yield"), "rende_texto")

    def test_canonical_id_is_preserved(self):
        self.assertEqual(canonical_rule_id("uma_coluna_so"), "uma_coluna_so")

    def test_non_string_rule_id_raises_type_error(self):
        with self.assertRaises(TypeError):
            canonical_rule_id(123)  # type: ignore[arg-type]


class CalculateParserScoresTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = _build_test_config()

    def test_nd_rule_is_not_counted_as_zero(self):
        scores = calculate_parser_scores(SCENARIO_RESULTS, self.config)

        # Workday: pesos 10/60/10/10/5/5; com uma_coluna_so n/d, o peso 60
        # é redistribuído proporcionalmente. Sem renormalização (n/d=0), a
        # nota seria 30.5; com renormalização, é 76.25 -> 76.
        self.assertEqual(scores["Workday"], 76)
        self.assertNotEqual(scores["Workday"], 31)

        # Greenhouse é neutro: média das 5 regras mensuráveis.
        self.assertEqual(scores["Greenhouse"], 72)

    def test_all_weight_on_nd_rule_returns_none(self):
        # Peso 100 na regra n/d e 0 no resto: o perfil ainda é calculado
        # só sobre as regras mensuráveis (renormalização total).
        config = make_config(
            {
                "PesoNaNd": {
                    "rende_texto": 0,
                    "uma_coluna_so": 100,
                    "sem_tabela_caixa_texto": 0,
                    "cabecalhos_reconheciveis": 0,
                    "contato_no_corpo": 0,
                    "datas_consistentes": 0,
                },
            }
        )
        scores = calculate_parser_scores(SCENARIO_RESULTS, config)
        # Sem nenhuma regra mensurável com peso > 0, não há base: n/d.
        self.assertIsNone(scores["PesoNaNd"])

    def test_weights_are_renormalized_proportionally(self):
        # Só duas regras mensuráveis com pesos 1 e 3: nota = (1*100 + 3*50)/4
        # = 62.5 -> 63 (meio para cima).
        results = [
            make_rule("rende_texto", 100),
            make_rule("datas_consistentes", 50),
            make_rule("uma_coluna_so", None),
        ]
        config = make_config(
            {
                "PesoA": {
                    "rende_texto": 1,
                    "uma_coluna_so": 0,
                    "sem_tabela_caixa_texto": 0,
                    "cabecalhos_reconheciveis": 0,
                    "contato_no_corpo": 0,
                    "datas_consistentes": 3,
                },
            }
        )
        self.assertEqual(calculate_parser_scores(results, config)["PesoA"], 63)

    def test_zero_weight_rule_is_excluded_from_that_parser(self):
        results = [
            make_rule("rende_texto", 100),
            make_rule("uma_coluna_so", 0),
            make_rule("sem_tabela_caixa_texto", 0),
            make_rule("cabecalhos_reconheciveis", 0),
            make_rule("contato_no_corpo", 0),
            make_rule("datas_consistentes", 0),
        ]
        config = make_config(
            {
                "SemRendimento": {
                    "rende_texto": 0,
                    "uma_coluna_so": 25,
                    "sem_tabela_caixa_texto": 25,
                    "cabecalhos_reconheciveis": 25,
                    "contato_no_corpo": 25,
                    "datas_consistentes": 0,
                },
            }
        )
        # Só as três regras com peso 25 contam: (0+0+0)/3 = 0.
        self.assertEqual(calculate_parser_scores(results, config)["SemRendimento"], 0)

    def test_different_parsers_use_their_own_weights(self):
        config = make_config(
            {
                "FocadaEmTexto": {
                    "rende_texto": 100,
                    "uma_coluna_so": 0,
                    "sem_tabela_caixa_texto": 0,
                    "cabecalhos_reconheciveis": 0,
                    "contato_no_corpo": 0,
                    "datas_consistentes": 0,
                },
                "FocadaEmCabecalhos": {
                    "rende_texto": 0,
                    "uma_coluna_so": 0,
                    "sem_tabela_caixa_texto": 0,
                    "cabecalhos_reconheciveis": 100,
                    "contato_no_corpo": 0,
                    "datas_consistentes": 0,
                },
            }
        )
        scores = calculate_parser_scores(SCENARIO_RESULTS, config)
        self.assertEqual(scores["FocadaEmTexto"], 100)
        self.assertEqual(scores["FocadaEmCabecalhos"], 70)

    def test_single_measurable_rule_returns_its_score(self):
        results = [make_rule("rende_texto", 42), make_rule("uma_coluna_so", None)]
        config = make_config(
            {
                "Unica": {
                    "rende_texto": 1,
                    "uma_coluna_so": 1,
                    "sem_tabela_caixa_texto": 1,
                    "cabecalhos_reconheciveis": 1,
                    "contato_no_corpo": 1,
                    "datas_consistentes": 1,
                },
            }
        )
        self.assertEqual(calculate_parser_scores(results, config)["Unica"], 42)

    def test_all_rules_nd_returns_none_for_every_parser(self):
        results = [
            make_rule("rende_texto", None),
            make_rule("uma_coluna_so", None),
            make_rule("sem_tabela_caixa_texto", None),
            make_rule("cabecalhos_reconheciveis", None),
            make_rule("contato_no_corpo", None),
            make_rule("datas_consistentes", None),
        ]
        scores = calculate_parser_scores(results, self.config)
        self.assertTrue(all(value is None for value in scores.values()))

    def test_empty_results_returns_none_for_every_parser(self):
        scores = calculate_parser_scores([], self.config)
        self.assertTrue(all(value is None for value in scores.values()))

    def test_unknown_rule_is_ignored_in_ponderation(self):
        results = SCENARIO_RESULTS + [make_rule("regra_desconhecida", 0)]
        scores = calculate_parser_scores(results, self.config)
        self.assertEqual(scores["Workday"], 76)
        self.assertEqual(scores["Greenhouse"], 72)

    def test_scores_are_ints_within_0_100(self):
        scores = calculate_parser_scores(SCENARIO_RESULTS, self.config)
        for value in scores.values():
            self.assertIsInstance(value, int)
            self.assertGreaterEqual(value, 0)
            self.assertLessEqual(value, 100)

    def test_result_order_follows_config_order(self):
        scores = calculate_parser_scores(SCENARIO_RESULTS, self.config)
        self.assertEqual(list(scores), list(self.config.parsers))

    def test_invalid_score_out_of_range_raises(self):
        for bad in (-1, 101, 1e9):
            with self.assertRaises(ValueError):
                calculate_parser_scores([make_rule("rende_texto", bad)], self.config)

    def test_non_numeric_score_raises(self):
        with self.assertRaises(ValueError):
            calculate_parser_scores(
                [make_rule("rende_texto", "80")],
                self.config,  # type: ignore[arg-type]
            )

    def test_duplicate_rule_raises(self):
        results = [make_rule("rende_texto", 10), make_rule("rende_texto", 20)]
        with self.assertRaises(ValueError):
            calculate_parser_scores(results, self.config)

    def test_non_parsers_config_raises_type_error(self):
        with self.assertRaises(TypeError):
            calculate_parser_scores(SCENARIO_RESULTS, None)  # type: ignore[arg-type]

    def test_results_must_be_a_sequence(self):
        with self.assertRaises(TypeError):
            calculate_parser_scores(SCENARIO_RESULTS[0], self.config)  # type: ignore[arg-type]


class CalculateOverallScoreTests(unittest.TestCase):
    def test_mean_ignores_nd(self):
        self.assertEqual(calculate_overall_score(SCENARIO_RESULTS), 72)

    def test_nd_is_not_counted_as_zero(self):
        # Se o n/d contasse como zero, a média seria 300/6 = 50.
        self.assertEqual(calculate_overall_score(SCENARIO_RESULTS), 72)
        self.assertNotEqual(calculate_overall_score(SCENARIO_RESULTS), 50)

    def test_all_nd_returns_none(self):
        results = [make_rule("rende_texto", None)]
        self.assertIsNone(calculate_overall_score(results))

    def test_empty_results_returns_none(self):
        self.assertIsNone(calculate_overall_score([]))

    def test_rounds_half_up(self):
        # (100 + 0) / 2 = 50 exato; use 100 e 1 -> 50.5 -> 51.
        self.assertEqual(
            calculate_overall_score(
                [make_rule("rende_texto", 100), make_rule("uma_coluna_so", 1)]
            ),
            51,
        )

    def test_invalid_score_raises(self):
        with self.assertRaises(ValueError):
            calculate_overall_score([make_rule("a", 101)])


class EvaluateAtsRulesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = _build_test_config()

    def test_returns_ats_report_with_counts_and_scores(self):
        report = evaluate_ats_rules(
            doc=None, parsers_config=self.config, results=SCENARIO_RESULTS
        )

        self.assertIsInstance(report, ATSReport)
        self.assertEqual(report.overall_score, 72)
        self.assertEqual(report.rules_total, 6)
        self.assertEqual(report.rules_measurable, 5)
        self.assertEqual(report.parser_scores["Workday"], 76)
        self.assertEqual(report.parser_scores["Greenhouse"], 72)

    def test_notes_include_estimate_disclaimer(self):
        report = evaluate_ats_rules(
            doc=None, parsers_config=self.config, results=SCENARIO_RESULTS
        )
        joined = "\n".join(report.notes)
        self.assertIn("ESTIMATIVAS", joined)
        self.assertIn("não garantem aprovação", joined)
        self.assertIn("config/parsers.yaml", joined)

    def test_notes_record_nd_exclusion(self):
        report = evaluate_ats_rules(
            doc=None, parsers_config=self.config, results=SCENARIO_RESULTS
        )
        joined = "\n".join(report.notes)
        self.assertIn("uma_coluna_so", joined)
        self.assertIn("n/d", joined)

    def test_notes_mention_renormalization(self):
        report = evaluate_ats_rules(
            doc=None, parsers_config=self.config, results=SCENARIO_RESULTS
        )
        self.assertTrue(any("renormaliz" in note.lower() for note in report.notes))

    def test_notes_record_unknown_rule(self):
        results = SCENARIO_RESULTS + [make_rule("regra_desconhecida", 10)]
        report = evaluate_ats_rules(
            doc=None, parsers_config=self.config, results=results
        )
        joined = "\n".join(report.notes)
        self.assertIn("regra_desconhecida", joined)
        # A nota desconhecida não altera o cálculo (a nota geral é a
        # média das 5 regras canônicas mensuráveis: 72).
        self.assertEqual(report.overall_score, 72)

    def test_all_nd_report_has_no_scores(self):
        results = [make_rule("rende_texto", None) for _ in range(6)]
        report = evaluate_ats_rules(
            doc=None, parsers_config=self.config, results=results
        )
        self.assertIsNone(report.overall_score)
        self.assertTrue(all(value is None for value in report.parser_scores.values()))
        joined = "\n".join(report.notes)
        self.assertIn("Nenhuma regra mensurável", joined)

    def test_partial_rule_set_is_reported(self):
        report = evaluate_ats_rules(
            doc=None, parsers_config=self.config, results=SCENARIO_RESULTS[:3]
        )
        self.assertEqual(report.rules_total, 3)
        self.assertEqual(report.rules_measurable, 2)
        joined = "\n".join(report.notes)
        self.assertIn("3 das 6", joined)

    def test_invalid_parsers_config_raises(self):
        with self.assertRaises(TypeError):
            evaluate_ats_rules(None, None, results=SCENARIO_RESULTS)  # type: ignore[arg-type]

    def test_invalid_lang_raises(self):
        with self.assertRaises(ValueError):
            evaluate_ats_rules(
                doc=None,
                parsers_config=self.config,
                lang="es",
                results=SCENARIO_RESULTS,
            )

    def test_lang_variant_accepted(self):
        report = evaluate_ats_rules(
            doc=None,
            parsers_config=self.config,
            lang="pt-BR",
            results=SCENARIO_RESULTS,
        )
        self.assertEqual(report.language, "pt")


class EvaluateWithRealRulesTests(unittest.TestCase):
    """Integração com as checagens reais e a config do repositório."""

    class _Doc:
        def __init__(self, text: str, metadata: dict | None = None) -> None:
            self.normalized_text = text
            self.raw_text = text
            self.metadata = metadata or {}
            self.source_type = "pdf"

    def setUp(self) -> None:
        self.config = load_parsers_config()

    def _doc(self) -> _Doc:
        # Sem sinais de múltiplas colunas (nenhuma linha com 4+ espaços): a
        # regra de layout volta n/d, como previsto por F3.2.
        text = (
            "Resumo\n"
            "Candidato com experiência em engenharia de software, automação "
            "de processos e análise de dados. "
            * 12
            + "\n"
            + "Experiência\n"
            + "Engenheiro de software em uma empresa de tecnologia, com foco "
            + "em automação, testes e integrações. " * 8
            + "\n"
            + "Formação\n"
            + "Ciência da Computação, universidade, conclusão em 2020. " * 6
        )
        return self._Doc(text)

    def test_default_rules_leave_layout_and_dates_as_nd_and_others_measure(self):
        report = evaluate_ats_rules(self._doc(), self.config, "pt")

        # F3.6: as 6 regras padrão. A coluna única (sem evidência) e as
        # datas (apenas ano solto) são n/d; 4 são mensuráveis: texto 100,
        # sem tabelas 100, cabeçalhos 75, contato 0. A nota geral é a
        # média das 4 (69); os pesos por parser são renormalizados. O
        # teste antigo esperava 5/3/92 (stale: antes da regra de contato/
        # data e omitindo o contato 0).
        self.assertEqual(report.rules_total, 6)
        self.assertEqual(report.rules_measurable, 4)
        self.assertIsNotNone(report.overall_score)
        self.assertEqual(report.overall_score, 69)  # (100 + 100 + 75 + 0) / 4

        by_id = {rule.rule_id: rule for rule in report.rules}
        self.assertEqual(by_id["check_text_yield"].score, 100)
        self.assertIsNone(by_id["uma_coluna_so"].score)
        self.assertEqual(by_id["sem_tabela_caixa_texto"].score, 100)
        self.assertEqual(by_id["cabecalhos_reconheciveis"].score, 75)
        self.assertEqual(by_id["check_contact_in_body"].score, 0)
        self.assertIsNone(by_id["check_date_consistency"].score)

        # Workday/Greenhouse com as 4 mensuráveis e pesos renormalizados:
        # 70/70 nesta configuração; Taleo/Lever mostram a matriz própria.
        self.assertEqual(report.parser_scores["Workday"], 70)
        self.assertEqual(report.parser_scores["Greenhouse"], 70)
        self.assertEqual(report.parser_scores["Taleo"], 73)
        self.assertEqual(report.parser_scores["Lever"], 66)
        self.assertNotEqual(
            report.parser_scores["Taleo"],
            report.parser_scores["Lever"],
        )

    def test_layout_and_dates_nd_are_reported_in_notes(self):
        report = evaluate_ats_rules(self._doc(), self.config, "pt")
        joined = "\n".join(report.notes)
        self.assertIn("uma_coluna_so", joined)
        self.assertIn("datas_consistentes", joined)
        self.assertIn("4 regra(s) mensurável(is)", joined)
        self.assertIn("não entram como zero", joined)
        # O teste antigo esperava "5 das 6"; com as 6 regras avaliadas a
        # nota de parcial não entra — o que importa é a lista das n/d e a
        # média das 4 mensuráveis.

    def test_report_renders_with_disclaimer_and_parser_table(self):
        report = evaluate_ats_rules(self._doc(), self.config, "pt")
        markdown = render_markdown_report(report, MatchResult())

        self.assertIn("Nota Geral ATS", markdown)
        self.assertIn("Workday", markdown)
        self.assertIn("estimativas", markdown.lower())
        self.assertIn("não garantem aprovação", markdown.lower())


if __name__ == "__main__":
    unittest.main()

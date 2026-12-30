"""Testes unitários da regra de volume de texto (US-3.1 / F3.1)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rules_engine import (
    DEFAULT_MIN_CHARS,
    DEFAULT_REFERENCE_CHARS,
    RuleResult,
    check_text_yield,
)


class CheckTextYieldTests(unittest.TestCase):
    def test_zero_chars_returns_zero_and_explains_count(self):
        result = check_text_yield("")

        self.assertEqual(result.score, 0)
        self.assertEqual(result.rule_id, "check_text_yield")
        self.assertEqual(result.label, "Rende texto")
        self.assertEqual(result.status, "alerta")
        self.assertIn("0 caracteres úteis", result.explanation)
        self.assertIn("nota 0", result.explanation)

    def test_80_chars_returns_zero(self):
        result = check_text_yield("a" * 80)

        self.assertEqual(result.score, 0)
        self.assertLess(result.score, 100)
        self.assertIn("80 caracteres úteis", result.explanation)
        self.assertIn("alerta", result.explanation.lower())

    def test_300_chars_returns_proportional_score(self):
        result = check_text_yield("a" * 300)

        self.assertEqual(result.score, 50)
        self.assertLess(result.score, 100)
        self.assertIn("300 caracteres úteis", result.explanation)
        self.assertIn("500", result.explanation)

    def test_1000_chars_returns_full_score(self):
        result = check_text_yield("a" * 1000)

        self.assertEqual(result.score, 100)
        self.assertEqual(result.status, "ok")
        self.assertIn("1000 caracteres úteis", result.explanation)
        self.assertIn("500", result.explanation)

    def test_1850_chars_returns_full_score_and_exact_count(self):
        result = check_text_yield("a" * 1850)

        self.assertEqual(result.score, 100)
        self.assertIn("1850 caracteres úteis", result.explanation)

    def test_220_chars_is_below_reference_and_alerts(self):
        result = check_text_yield("a" * 220)

        self.assertEqual(result.score, 30)
        self.assertLess(result.score, 100)
        self.assertIn("220 caracteres úteis", result.explanation)
        self.assertIn("500", result.explanation)
        self.assertIn("abaixo", result.explanation.lower())
        self.assertIn("alerta", result.explanation.lower())

    def test_99_and_100_chars_are_below_linear_scale(self):
        self.assertEqual(check_text_yield("a" * 99).score, 0)
        self.assertEqual(check_text_yield("a" * 100).score, 0)

    def test_499_and_500_chars_boundary(self):
        self.assertEqual(check_text_yield("a" * 499).score, 99)
        self.assertEqual(check_text_yield("a" * 500).score, 100)

    def test_whitespace_and_control_characters_do_not_count(self):
        result = check_text_yield("  a  b  \n\tc  ")

        self.assertEqual(result.score, 0)
        self.assertIn("3 caracteres úteis", result.explanation)

    def test_custom_thresholds_are_respected(self):
        # (100 - 50) / (200 - 50) * 100 = 33,33 -> 33 (truncado)
        result = check_text_yield("a" * 100, reference_chars=200, min_chars=50)

        self.assertEqual(result.score, 33)
        self.assertIn("200", result.explanation)
        self.assertIn("50", result.explanation)

    def test_equal_thresholds_behave_as_binary(self):
        self.assertEqual(check_text_yield("a" * 500, 500, 500).score, 100)
        self.assertEqual(check_text_yield("a" * 499, 500, 500).score, 0)

    def test_invalid_thresholds_raise_value_error(self):
        with self.assertRaises(ValueError):
            check_text_yield("a" * 100, reference_chars=50, min_chars=100)

        with self.assertRaises(ValueError):
            check_text_yield("a" * 100, reference_chars=500, min_chars=-1)

    def test_result_is_deterministic(self):
        text = "Currículo de exemplo. " * 40 + "\n\n" + "Habilidade: Python. " * 20

        first = check_text_yield(text)
        second = check_text_yield(text)
        self.assertEqual(first, second)

    def test_score_is_integer(self):
        self.assertIsInstance(check_text_yield("a" * 300).score, int)

    def test_score_is_monotonic_with_volume(self):
        scores = [
            check_text_yield("a" * length).score
            for length in (0, 50, 99, 100, 250, 499, 500, 501, 1000)
        ]

        self.assertEqual(scores, [0, 0, 0, 0, 37, 99, 100, 100, 100])
        self.assertEqual(scores, sorted(scores))
        self.assertTrue(all(0 <= score <= 100 for score in scores))

    def test_whitespace_does_not_reduce_adequate_text(self):
        result = check_text_yield("a" * 500 + " " * 10_000)

        self.assertEqual(result.score, 100)
        self.assertIn("500 caracteres úteis", result.explanation)

    def test_status_matches_explanation_across_range(self):
        for length in range(1001):
            result = check_text_yield("a" * length)
            explanation = result.explanation.lower()

            if result.score == 100:
                self.assertEqual(result.status, "ok")
                self.assertIn("volume adequado", explanation)
            elif result.score >= 50:
                self.assertEqual(result.status, "atencao")
                self.assertIn("atenção", explanation)
            else:
                self.assertEqual(result.status, "alerta")
                self.assertIn("alerta", explanation)

    def test_rule_result_supports_null_score_for_nd(self):
        result = RuleResult(
            rule_id="check_single_column",
            label="Uma coluna só",
            score=None,
            explanation="Inconclusivo a partir do texto puro.",
        )

        self.assertIsNone(result.score)
        self.assertEqual(result.status, "n/d")
        self.assertEqual(result.id, "check_single_column")

    def test_default_constants_match_spec(self):
        self.assertEqual(DEFAULT_MIN_CHARS, 100)
        self.assertEqual(DEFAULT_REFERENCE_CHARS, 500)


if __name__ == "__main__":
    unittest.main()

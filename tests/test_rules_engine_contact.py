"""Testes da regra F3.4 — validação de contato no corpo do documento (US-3.4).

Cenários do Gherkin: e-mail + telefone = 100; apenas e-mail = 50 com alerta
específico do telefone ausente; apenas telefone = 50 com alerta do e-mail
ausente; nenhum dos dois = 0. Inclui falsos positivos (anos, datas, CEPs, CPF
formatado e e-mails malformados) e privacidade (a explicação não repete PII).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config_loader import load_parsers_config
from rules_engine import (
    canonical_rule_id,
    check_contact_in_body,
    evaluate_ats_rules,
)


class ContactInBodyScenarioTests(unittest.TestCase):
    """Cenários do Gherkin da US-3.4."""

    def test_email_and_phone_return_100(self):
        text = "Ana Silva\nContato: ana.silva@email.com\nTelefone: +55 (11) 98765-4321"

        result = check_contact_in_body(text)

        self.assertEqual(result.score, 100)
        self.assertEqual(result.status, "ok")
        self.assertIn("E-mail e telefone válidos", result.explanation)
        self.assertNotIn("falta", result.explanation.lower())

    def test_email_only_returns_50_and_alerts_missing_phone(self):
        text = "Ana Silva\nContato: ana.silva@email.com\nExperiência: 2021-2025."

        result = check_contact_in_body(text)

        self.assertEqual(result.score, 50)
        self.assertEqual(result.status, "atencao")
        self.assertIn(
            "telefone não foi encontrado no corpo do texto extraído", result.explanation
        )
        self.assertIn("Nota 50", result.explanation)

    def test_phone_only_returns_50_and_alerts_missing_email(self):
        text = "Contato: 11 98765-4321\nExperiência: 2021-2025."

        result = check_contact_in_body(text)

        self.assertEqual(result.score, 50)
        self.assertEqual(result.status, "atencao")
        self.assertIn(
            "e-mail não foi encontrado no corpo do texto extraído", result.explanation
        )

    def test_nothing_returns_0(self):
        text = "Experiência em Python, automação e análise de dados. 2021-2025."

        result = check_contact_in_body(text)

        self.assertEqual(result.score, 0)
        self.assertEqual(result.status, "alerta")
        self.assertIn("Nenhum e-mail válido nem telefone válido", result.explanation)


class PhoneFormatsTests(unittest.TestCase):
    """Formatos BR e internacionais aceitos."""

    def test_brazilian_landline_with_ddd(self):
        self.assertEqual(check_contact_in_body("11 3333-4444").score, 50)

    def test_brazilian_mobile_with_ddd(self):
        self.assertEqual(check_contact_in_body("(11) 98765-4321").score, 50)

    def test_brazilian_mobile_without_separators(self):
        self.assertEqual(check_contact_in_body("11987654321").score, 50)

    def test_brazilian_mobile_with_country_code(self):
        self.assertEqual(check_contact_in_body("+55 (11) 98765-4321").score, 50)

    def test_brazilian_mobile_with_zero_country_code(self):
        self.assertEqual(check_contact_in_body("0055 11 98765-4321").score, 50)

    def test_international_us_format(self):
        result = check_contact_in_body("Call me at +1-555-0199 or email me.")

        self.assertEqual(result.score, 50)
        self.assertIn("telefone", result.explanation.lower())

    def test_international_portugal_format(self):
        self.assertEqual(check_contact_in_body("+351 912 345 678").score, 50)

    def test_international_phone_with_email_returns_100(self):
        result = check_contact_in_body("+1-555-0199 / ana.silva@email.com")

        self.assertEqual(result.score, 100)

    def test_email_with_subdomain_and_plus_tag(self):
        text = "ana.silva+teste@mail.co.uk.br +55 (11) 98765-4321"

        self.assertEqual(check_contact_in_body(text).score, 100)

    def test_email_is_case_insensitive(self):
        self.assertEqual(
            check_contact_in_body("Ana.Silva@Email.COM +55 11 98765-4321").score,
            100,
        )

    def test_email_with_trailing_punctuation(self):
        self.assertEqual(
            check_contact_in_body("Escreva para ana.silva@email.com.").score, 50
        )

    def test_contact_information_is_split_by_whitespace(self):
        text = "ana.silva@email.com\n+55 (11)\n98765-4321"

        self.assertEqual(check_contact_in_body(text).score, 100)


class FalsePositiveTests(unittest.TestCase):
    """Datas, faixas de anos, CEPs e números não devem virar telefone."""

    def test_year_range_alone_returns_0(self):
        self.assertEqual(check_contact_in_body("Experiência 2021-2025.").score, 0)

    def test_year_range_with_email_returns_50(self):
        text = "ana.silva@email.com\nExperiência 2021-2025."

        self.assertEqual(check_contact_in_body(text).score, 50)

    def test_date_range_alone_returns_0(self):
        text = "01/01/2021 a 15/03/2021\nFormação 2019-2021."

        self.assertEqual(check_contact_in_body(text).score, 0)

    def test_cep_alone_returns_0(self):
        self.assertEqual(
            check_contact_in_body("CEP 01310-100, Rua das Acácias").score, 0
        )

    def test_formatted_cpf_alone_returns_0(self):
        self.assertEqual(check_contact_in_body("CPF 123.456.789-01").score, 0)

    def test_long_number_alone_returns_0(self):
        self.assertEqual(check_contact_in_body("12345678901234567890").score, 0)

    def test_invalid_emails_are_ignored(self):
        text = "ana@ ana@localhost ana@domain.123 a..b@example.com @example.com"

        self.assertEqual(check_contact_in_body(text).score, 0)

    def test_invalid_phone_alone_returns_0(self):
        # 9 dígitos no formato BR: não é telefone válido.
        self.assertEqual(check_contact_in_body("11 333-4444").score, 0)

    def test_dates_do_not_create_a_phone(self):
        text = "01/2022 a 06/2024 na experiência. 2021-2025 na formação."

        self.assertEqual(check_contact_in_body(text).score, 0)


class PrivacyTests(unittest.TestCase):
    """O resultado não deve expor PII para fora da regra."""

    def test_explanation_does_not_contain_email_or_phone(self):
        email = "contato.secreto@exemplo.com"
        phone = "+55 (11) 98765-4321"
        text = f"Contato: {email} / {phone}"

        result = check_contact_in_body(text)

        self.assertEqual(result.score, 100)
        self.assertNotIn(email, result.explanation)
        self.assertNotIn(phone, result.explanation)
        self.assertNotIn("contato.secreto", result.explanation)

    def test_explanation_does_not_echo_other_body_text(self):
        text = "Projetos Secretos do Candidato\nana.silva@email.com\n+55 11 98765-4321"

        result = check_contact_in_body(text)

        self.assertNotIn("Projetos Secretos", result.explanation)

    def test_found_and_missing_are_empty(self):
        result = check_contact_in_body("ana.silva@email.com +55 11 98765-4321")

        self.assertEqual(result.found, ())
        self.assertEqual(result.missing, ())

    def test_result_does_not_reveal_absent_value(self):
        result = check_contact_in_body("somente um e-mail aqui@example.com")

        self.assertNotIn("98765", result.explanation)
        self.assertNotIn("telefone: ", result.explanation.lower())


class ContractTests(unittest.TestCase):
    def test_rule_id_and_label(self):
        result = check_contact_in_body("ana.silva@email.com +55 11 98765-4321")

        self.assertEqual(result.rule_id, "check_contact_in_body")
        self.assertEqual(result.label, "Contato no corpo")
        self.assertIsInstance(result.score, int)

    def test_score_is_0_50_or_100(self):
        scores = {
            check_contact_in_body("").score,
            check_contact_in_body("ana.silva@email.com").score,
            check_contact_in_body("11 98765-4321").score,
            check_contact_in_body("ana.silva@email.com +55 11 98765-4321").score,
        }

        self.assertEqual(scores, {0, 50, 100})

    def test_empty_text_returns_0(self):
        self.assertEqual(check_contact_in_body("").score, 0)
        self.assertEqual(check_contact_in_body("   \n\t ").score, 0)

    def test_non_string_raises_type_error(self):
        with self.assertRaises(TypeError):
            check_contact_in_body(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_contact_in_body(123)  # type: ignore[arg-type]

    def test_result_is_deterministic(self):
        text = "ana.silva@email.com +55 (11) 98765-4321"

        first = check_contact_in_body(text)
        second = check_contact_in_body(text)
        self.assertEqual(first, second)


class IntegrationTests(unittest.TestCase):
    """A regra entra na agregação e na nota por parser (F3.6)."""

    class _Doc:
        def __init__(self, text: str) -> None:
            self.normalized_text = text
            self.raw_text = text
            self.metadata: dict = {}
            self.source_type = "pdf"

    def setUp(self) -> None:
        self.config = load_parsers_config()

    def _doc_with_contact(self) -> _Doc:
        text = (
            "Resumo\n"
            "Candidato com experiência em engenharia de software e automação. "
            * 6
            + "\nExperiência\n"
            + "Engenheiro de software em uma empresa de tecnologia, com foco "
            + "em automação e testes. " * 6
            + "\nFormação\n"
            + "Ciência da Computação, universidade, conclusão em 2020. " * 4
            + "\nContato\n"
            + "ana.silva@email.com\n+55 (11) 98765-4321\n"
        )
        return self._Doc(text)

    def test_default_results_include_the_contact_rule(self):
        report = evaluate_ats_rules(self._doc_with_contact(), self.config, "pt")

        self.assertEqual(report.rules_total, 6)
        contact = next(
            rule
            for rule in report.rules
            if canonical_rule_id(rule.rule_id) == "contato_no_corpo"
        )
        self.assertEqual(contact.score, 100)
        self.assertIn("E-mail e telefone válidos", contact.explanation)

    def test_contact_rule_is_weighted_by_parser(self):
        # Com a regra isolada e mensurável, a renormalização dá 100 em todos
        # os perfis — prova que o alias casou com o peso em config/parsers.yaml.
        from rules_engine import calculate_parser_scores

        scores = calculate_parser_scores(
            [check_contact_in_body("ana.silva@email.com +55 11 98765-4321")],
            self.config,
        )

        self.assertEqual(set(scores.values()), {100})

    def test_missing_contact_lowers_the_general_score(self):
        without_contact = evaluate_ats_rules(
            self._Doc("Resumo\n" + "texto de currículo. " * 60), self.config, "pt"
        )
        with_contact = evaluate_ats_rules(
            self._Doc(
                "Resumo\n"
                + "texto de currículo. " * 60
                + "\nana.silva@email.com\n+55 11 98765-4321\n"
            ),
            self.config,
            "pt",
        )

        self.assertIsNotNone(without_contact.overall_score)
        self.assertIsNotNone(with_contact.overall_score)
        self.assertGreater(with_contact.overall_score, without_contact.overall_score)

    def test_canonical_alias_maps_contact_rule(self):
        self.assertEqual(canonical_rule_id("check_contact_in_body"), "contato_no_corpo")
        self.assertEqual(canonical_rule_id("contato_no_corpo"), "contato_no_corpo")


if __name__ == "__main__":
    unittest.main()

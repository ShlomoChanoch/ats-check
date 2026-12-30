"""Testes unitários da pontuação ponderada de stack (US-4.3 / F4.3).

Cobre os três cenários Gherkin da história, exclusão bilateral de peso 0,
fallback neutro, pesos 1-5, default weight, case-insensitivity, detecção
segura de símbolos técnicos (C#, C++, .NET, Node.js, CI/CD) e erros de
peso inválido (sem divisão por zero).
"""

import itertools
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config_loader import WeightsConfig, load_weights_config
from matcher import (
    TechMatch,
    compute_tech_score,
    extract_technologies,
    normalize_tech_name,
)


def pairs(breakdown):
    """Converte found/missing/excluded em listas de tuplas para asserções."""
    return [(match.tech, match.weight) for match in breakdown]


def _reference_tech_score(job_techs, cv_techs, weights):
    """Implementação referencial direta da fórmula (para teste de propriedade).

    ``weights`` deve estar normalizado (chaves casefold). Retorna
    ``(s_tech, found, missing)`` com missing estável por peso decrescente.
    """
    cv_keys = {normalize_tech_name(tech) for tech in cv_techs}
    seen: set[str] = set()
    numerator = denominator = 0
    found: list[tuple[str, int]] = []
    missing: list[tuple[str, int]] = []

    for tech in job_techs:
        key = normalize_tech_name(tech)
        if key in seen:
            continue
        seen.add(key)
        weight = weights.get(key, 1)
        if weight == 0:
            continue
        if key in cv_keys:
            numerator += weight
            found.append((tech, weight))
        else:
            missing.append((tech, weight))
        denominator += weight

    missing.sort(key=lambda pair: pair[1], reverse=True)
    score = 0.5 if denominator == 0 else numerator / denominator
    return score, found, missing


class TechScoreGherkinTests(unittest.TestCase):
    def test_scenario_basic_weights_1_to_5(self):
        """Cenário: Python (5) e Docker (3); CV só com Python -> 0.625."""
        result = compute_tech_score(
            ["Python", "Docker"],
            ["Python"],
            {"Python": 5, "Docker": 3},
        )

        self.assertEqual(result.s_tech, 0.625)
        self.assertAlmostEqual(result.s_tech, 5 / (5 + 3))
        self.assertFalse(result.neutral)
        self.assertEqual(pairs(result.found), [("Python", 5)])
        self.assertEqual(pairs(result.missing), [("Docker", 3)])
        self.assertEqual(result.excluded, [])

    def test_scenario_zero_weight_excluded_bilateral(self):
        """Cenário: PHP peso 0 é removida do numerador e do denominador."""
        result = compute_tech_score(
            ["PHP", "Python"],
            ["Python", "PHP"],
            {"PHP": 0, "Python": 4},
        )

        self.assertEqual(result.s_tech, 1.0)
        self.assertEqual(pairs(result.found), [("Python", 4)])
        self.assertEqual(result.missing, [])
        self.assertEqual(pairs(result.excluded), [("PHP", 0)])

    def test_scenario_zero_weight_absent_from_cv(self):
        """Cenário exato: CV tem Python e não tem PHP; PHP sai dos dois lados."""
        result = compute_tech_score(
            ["PHP", "Python"],
            ["Python"],
            {"PHP": 0, "Python": 4},
        )

        self.assertEqual(result.s_tech, 1.0)
        self.assertEqual(pairs(result.found), [("Python", 4)])
        self.assertEqual(result.missing, [])
        self.assertEqual(pairs(result.excluded), [("PHP", 0)])

    def test_scenario_zero_weight_only_is_neutral(self):
        """Vaga só com tecnologia de peso 0 -> denominador 0 -> 0.5."""
        result = compute_tech_score(["PHP"], ["PHP"], {"PHP": 0})

        self.assertEqual(result.s_tech, 0.5)
        self.assertTrue(result.neutral)
        self.assertEqual(pairs(result.excluded), [("PHP", 0)])
        self.assertEqual(result.found, [])
        self.assertEqual(result.missing, [])

    def test_scenario_empty_job_is_neutral(self):
        """Vaga sem nenhuma tecnologia listada -> 0.5."""
        result = compute_tech_score([], ["Python"], {"Python": 5})

        self.assertEqual(result.s_tech, 0.5)
        self.assertTrue(result.neutral)
        self.assertEqual(result.found, [])
        self.assertEqual(result.missing, [])

    def test_scenario_all_weights_zero_is_neutral(self):
        """Todas as techs da vaga com peso 0 -> 0.5, sem divisão por zero."""
        result = compute_tech_score(
            ["Python", "Docker"],
            ["Python", "Docker"],
            {"Python": 0, "Docker": 0},
        )

        self.assertEqual(result.s_tech, 0.5)
        self.assertTrue(result.neutral)
        self.assertEqual(pairs(result.excluded), [("Python", 0), ("Docker", 0)])

    def test_missing_ordered_by_weight_descending(self):
        """Ausentes vêm do maior peso para o menor."""
        result = compute_tech_score(
            ["A", "B", "C"],
            ["A"],
            {"A": 1, "B": 5, "C": 3},
        )

        self.assertEqual(result.s_tech, 1 / 9)
        self.assertEqual(pairs(result.found), [("A", 1)])
        self.assertEqual(pairs(result.missing), [("B", 5), ("C", 3)])

    def test_default_weight_for_unlisted_technology(self):
        """Tech não listada no YAML usa o peso padrão configurável."""
        result = compute_tech_score(
            ["Python", "Go"],
            ["Python"],
            {"Python": 5},
            default_weight=2,
        )

        self.assertAlmostEqual(result.s_tech, 5 / 7)
        self.assertEqual(pairs(result.missing), [("Go", 2)])

    def test_default_weight_is_one_when_not_configured(self):
        result = compute_tech_score(
            ["Python", "Go"],
            ["Python"],
            {"Python": 5},
        )

        self.assertAlmostEqual(result.s_tech, 5 / 6)
        self.assertEqual(pairs(result.missing), [("Go", 1)])

    def test_default_weight_zero_excludes_unlisted_technology(self):
        result = compute_tech_score(
            ["Python", "Go"],
            ["Python", "Go"],
            {"Python": 5},
            default_weight=0,
        )

        self.assertEqual(result.s_tech, 1.0)
        self.assertEqual(pairs(result.found), [("Python", 5)])
        self.assertEqual(pairs(result.excluded), [("Go", 0)])

    def test_no_matches_scores_zero(self):
        result = compute_tech_score(
            ["Python"],
            ["Docker"],
            {"Python": 5, "Docker": 3},
        )

        self.assertEqual(result.s_tech, 0.0)
        self.assertFalse(result.neutral)
        self.assertEqual(pairs(result.found), [])
        self.assertEqual(pairs(result.missing), [("Python", 5)])

    def test_empty_string_job_is_neutral(self):
        result = compute_tech_score("", ["Python"], {"Python": 5})

        self.assertEqual(result.s_tech, 0.5)
        self.assertTrue(result.neutral)

    def test_generator_and_set_inputs(self):
        result = compute_tech_score(
            (tech for tech in ["Python", "Docker"]),
            {"Docker", "Python"},
            {"Python": 5, "Docker": 3},
        )

        self.assertEqual(result.s_tech, 1.0)
        self.assertEqual(len(result.found), 2)

    def test_plain_mapping_with_default_key_shim(self):
        result = compute_tech_score(
            ["Python", "Go"],
            ["Python"],
            {"Python": 5, "default_tech_weight": 2},
        )

        self.assertAlmostEqual(result.s_tech, 5 / 7)
        self.assertEqual(pairs(result.missing), [("Go", 2)])

    def test_list_items_can_be_free_text(self):
        """Itens de lista com texto livre são expandidos para techs conhecidas."""
        result = compute_tech_score(
            ["Python and Docker", "Kubernetes"],
            ["Python"],
            {"Python": 5, "Docker": 3, "Kubernetes": 4},
        )

        self.assertAlmostEqual(result.s_tech, 5 / 12)
        self.assertEqual(pairs(result.missing), [("Kubernetes", 4), ("Docker", 3)])

    def test_case_insensitive_matching(self):
        result = compute_tech_score(
            ["python", "DOCKER"],
            ["PYTHON"],
            {"Python": 5, "Docker": 3},
        )

        self.assertEqual(result.s_tech, 0.625)
        self.assertEqual(pairs(result.found), [("python", 5)])
        self.assertEqual(pairs(result.missing), [("DOCKER", 3)])

    def test_duplicate_job_technologias_count_once(self):
        result = compute_tech_score(
            ["Python", "PYTHON", "Python"],
            ["Python"],
            {"Python": 5},
        )

        self.assertEqual(result.s_tech, 1.0)
        self.assertEqual(len(result.found), 1)
        self.assertEqual(pairs(result.found), [("Python", 5)])

    def test_cv_technologias_not_in_job_are_ignored(self):
        result = compute_tech_score(
            ["Python"],
            ["Python", "Go"],
            {"Python": 5, "Go": 2},
        )

        self.assertEqual(result.s_tech, 1.0)
        self.assertEqual(pairs(result.found), [("Python", 5)])
        self.assertEqual(result.missing, [])

    def test_none_inputs_are_neutral(self):
        result = compute_tech_score(None, None, {"Python": 5})

        self.assertEqual(result.s_tech, 0.5)
        self.assertTrue(result.neutral)

    def test_weights_config_object(self):
        """Aceita WeightsConfig (com technologies/default_tech_weight)."""
        config = WeightsConfig(
            criteria={
                "Tecnologias": 30,
                "Cargo": 25,
                "Nível": 20,
                "Modalidade": 10,
                "Localização": 10,
                "Salário": 5,
            },
            technologies={"Python": 5, "Docker": 3},
            default_tech_weight=2,
        )

        result = compute_tech_score(["Python", "Go"], ["Python"], config)

        self.assertAlmostEqual(result.s_tech, 5 / 7)
        self.assertEqual(pairs(result.missing), [("Go", 2)])

    def test_config_like_mapping(self):
        """Aceita um dicionário no formato config-like plano."""
        result = compute_tech_score(
            ["Python", "Go"],
            ["Python"],
            {"technologies": {"Python": 5}, "default_tech_weight": 2},
        )

        self.assertAlmostEqual(result.s_tech, 5 / 7)
        self.assertEqual(pairs(result.missing), [("Go", 2)])

    def test_string_inputs_are_treated_as_text(self):
        """Strings livres extraem as tecnologias conhecidas."""
        result = compute_tech_score(
            "Preciso de Python e Docker",
            "Trabalho com Python e algumas ciências",
            {"Python": 5, "Docker": 3},
        )

        self.assertEqual(result.s_tech, 0.625)
        self.assertEqual(pairs(result.found), [("Python", 5)])

    def test_extract_technologies_safe_boundaries(self):
        """Fronteiras seguras para C#, C++, .NET, Node.js, CI/CD e SQL."""
        weights = {
            "C#": 5,
            "C++": 4,
            "C": 3,
            ".NET": 5,
            "Node.js": 4,
            "CI/CD": 3,
            "SQL": 4,
            "Go": 2,
        }
        text = "Uso C# e C++ e .NET e Node.js e CI/CD e SQL. Não é MySQL nem Google."

        found = extract_technologies(text, weights)

        self.assertEqual(
            found,
            ["C#", "C++", ".NET", "Node.js", "CI/CD", "SQL"],
        )
        self.assertNotIn("C", found)
        self.assertNotIn("Go", found)

    def test_extract_technologies_deduplicates_and_keeps_order(self):
        found = extract_technologies(
            "python PYTHON docker Docker",
            {"Python": 5, "Docker": 3},
        )

        self.assertEqual(found, ["Python", "Docker"])

    def test_string_unknown_single_token_uses_default_weight(self):
        result = compute_tech_score(
            "PHP",
            "PHP",
            {"Python": 5},
            default_weight=2,
        )

        self.assertEqual(result.s_tech, 1.0)
        self.assertEqual(pairs(result.found), [("PHP", 2)])

    def test_found_keeps_job_order(self):
        result = compute_tech_score(
            ["Docker", "Python"],
            ["Docker", "Python"],
            {"Python": 5, "Docker": 3},
        )

        self.assertEqual(pairs(result.found), [("Docker", 3), ("Python", 5)])

    def test_score_property_is_alias(self):
        result = compute_tech_score(["Python"], ["Python"], {"Python": 5})

        self.assertEqual(result.score, result.s_tech)

    def test_invalid_weights_raise(self):
        invalid_maps = [
            {"Python": 6},
            {"Python": -1},
            {"Python": 2.5},
            {"Python": True},
            {"Python": "5"},
        ]
        for weights in invalid_maps:
            with (
                self.subTest(weights=weights),
                self.assertRaises((ValueError, TypeError)),
            ):
                compute_tech_score(["Python"], ["Python"], weights)

    def test_invalid_default_weight_raises(self):
        with self.assertRaises(ValueError):
            compute_tech_score(
                ["Python"],
                ["Python"],
                {"Python": 5},
                default_weight=6,
            )

    def test_invalid_weights_type_raises(self):
        with self.assertRaises(TypeError):
            compute_tech_score(
                ["Python"],
                ["Python"],
                "Python",  # type: ignore[arg-type]
            )

    def test_weighted_formula_with_pesos_1_to_5(self):
        """Fórmula completa: pesos 5,4,3,2,1 e três techs encontradas."""
        result = compute_tech_score(
            ["Python", "Docker", "Kubernetes", "SQL", "Go"],
            ["Python", "Kubernetes", "Go"],
            {
                "Python": 5,
                "Docker": 4,
                "Kubernetes": 3,
                "SQL": 2,
                "Go": 1,
            },
        )

        # Numerador 5+3+1 = 9; denominador 5+4+3+2+1 = 15.
        self.assertEqual(result.s_tech, 0.6)
        self.assertEqual(
            pairs(result.found),
            [("Python", 5), ("Kubernetes", 3), ("Go", 1)],
        )
        self.assertEqual(pairs(result.missing), [("Docker", 4), ("SQL", 2)])

    def test_zero_weight_in_the_middle_does_not_change_denominator(self):
        result = compute_tech_score(
            ["Python", "PHP", "Docker"],
            ["Python", "Docker"],
            {"Python": 5, "PHP": 0, "Docker": 3},
        )

        self.assertEqual(result.s_tech, 1.0)
        self.assertEqual(pairs(result.found), [("Python", 5), ("Docker", 3)])
        self.assertEqual(result.missing, [])
        self.assertEqual(pairs(result.excluded), [("PHP", 0)])

    def test_all_weight_combinations_are_bounded_and_neutral_when_zero(self):
        """Invariante: 0 <= s_tech <= 1 e exatamente 0.5 sem denominador."""
        for job_weight, cv_weight, default_weight in itertools.product(
            range(6), range(6), range(6)
        ):
            weights = {
                "Python": job_weight,
                "Docker": cv_weight,
                "Go": default_weight,
            }
            result = compute_tech_score(
                ["Python", "Docker", "Go"],
                ["Python", "Docker"],
                weights,
            )
            with self.subTest(
                job_weight=job_weight,
                cv_weight=cv_weight,
                default_weight=default_weight,
            ):
                self.assertGreaterEqual(result.s_tech, 0.0)
                self.assertLessEqual(result.s_tech, 1.0)
                expected_denominator = job_weight + cv_weight + default_weight
                if expected_denominator == 0:
                    self.assertEqual(result.s_tech, 0.5)
                    self.assertTrue(result.neutral)
                else:
                    self.assertFalse(result.neutral)

    def test_matches_reference_implementation_exhaustively(self):
        """Compara com uma referência direta para todo conjunto de pesos."""
        job = ["Python", "Docker", "Go"]
        cv_subsets = [
            list(combo)
            for size in range(len(job) + 1)
            for combo in itertools.combinations(job, size)
        ]

        for weights in itertools.product(range(6), repeat=len(job)):
            weight_map = {
                normalize_tech_name(tech): weight for tech, weight in zip(job, weights)
            }
            for cv in cv_subsets:
                result = compute_tech_score(job, cv, weight_map)
                expected_score, expected_found, expected_missing = (
                    _reference_tech_score(job, cv, weight_map)
                )
                with self.subTest(weights=weights, cv=cv):
                    self.assertAlmostEqual(result.s_tech, expected_score)
                    self.assertEqual(
                        [(m.tech, m.weight) for m in result.found],
                        expected_found,
                    )
                    self.assertEqual(
                        [(m.tech, m.weight) for m in result.missing],
                        expected_missing,
                    )


class TechNameNormalizationTests(unittest.TestCase):
    def test_normalize_tech_name(self):
        self.assertEqual(normalize_tech_name("  Python  "), "python")
        self.assertEqual(normalize_tech_name("C#"), "c#")
        self.assertEqual(normalize_tech_name("C++"), "c++")
        self.assertEqual(normalize_tech_name(".NET"), ".net")

    def test_normalize_rejects_non_string(self):
        with self.assertRaises(TypeError):
            normalize_tech_name(42)  # type: ignore[arg-type]


class TechMatchTupleTests(unittest.TestCase):
    def test_tech_match_is_tuple_compatible(self):
        match = TechMatch("Python", 5)

        self.assertEqual(match, ("Python", 5))
        self.assertEqual(match[0], "Python")
        self.assertEqual(match.tech, "Python")
        self.assertEqual(match.weight, 5)


class PackageImportTests(unittest.TestCase):
    def test_compute_tech_score_available_as_package_module(self):
        """Também é importável como ``src.matcher`` (pacote do repositório)."""
        from src.matcher import compute_tech_score as package_fn

        result = package_fn(["Python"], ["Python"], {"Python": 5})

        self.assertEqual(result.s_tech, 1.0)
        self.assertEqual(pairs(result.found), [("Python", 5)])


class WeightsConfigIntegrationTests(unittest.TestCase):
    def test_weights_from_yaml_with_zero_and_default(self):
        """Integra config/weights.yaml (parse) com compute_tech_score."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.yaml"
            path.write_text(
                """
version: 1
criteria:
  Tecnologias: 30
  Cargo: 25
  Nível: 20
  Modalidade: 10
  Localização: 10
  Salário: 5
technologies:
  Python: 5
  Docker: 0
default_tech_weight: 2
""",
                encoding="utf-8",
            )
            config = load_weights_config(path)

        result = compute_tech_score(
            ["Python", "Docker", "Go"],
            ["Python", "Go"],
            config,
        )

        # Python 5 + Go default 2 = 7; Docker peso 0 removida dos dois lados.
        self.assertEqual(result.s_tech, 1.0)
        self.assertEqual(pairs(result.found), [("Python", 5), ("Go", 2)])
        self.assertEqual(pairs(result.excluded), [("Docker", 0)])

"""Testes unitários da US-1.2 — leitura e normalização de configurações YAML.

Executar a partir da raiz do repositório:

    python -m unittest discover -s tests -v

ou, com pytest:

    python -m pytest tests/test_config_loader.py -q
"""

from __future__ import annotations

import math
import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from src.config_loader import (
    CRITERIA_ORDER,
    DEFAULT_TECH_WEIGHT,
    RULE_ORDER,
    ConfigError,
    ConfigFileError,
    ConfigSchemaError,
    ConfigSyntaxError,
    load_parsers_config,
    load_weights_config,
    normalize_weights,
)


def _write(directory: Path, content: str) -> Path:
    path = directory / "config.yaml"
    path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")
    return path


class NormalizeWeightsTests(unittest.TestCase):
    def test_divides_arbitrary_weights_by_total_and_sums_exactly_one(self):
        raw = {
            "Tecnologias": 60,
            "Cargo": 50,
            "Nível": 40,
            "Modalidade": 20,
            "Localização": 20,
            "Salário": 10,
        }
        normalized = normalize_weights(raw)

        self.assertEqual(set(normalized), set(raw))
        self.assertAlmostEqual(normalized["Tecnologias"], 0.30, places=15)
        self.assertAlmostEqual(normalized["Cargo"], 0.25, places=15)
        self.assertAlmostEqual(normalized["Nível"], 0.20, places=15)
        self.assertAlmostEqual(normalized["Modalidade"], 0.10, places=15)
        self.assertAlmostEqual(normalized["Localização"], 0.10, places=15)
        self.assertAlmostEqual(normalized["Salário"], 0.05, places=15)
        self.assertEqual(math.fsum(normalized.values()), 1.0)
        self.assertEqual(sum(normalized.values()), 1.0)

    def test_preserves_order_and_does_not_mutate_input(self):
        raw = {"B": 1, "A": 3}
        snapshot = dict(raw)
        normalized = normalize_weights(raw)
        self.assertEqual(list(normalized), ["B", "A"])
        self.assertEqual(raw, snapshot)
        self.assertEqual(normalized, {"B": 0.25, "A": 0.75})

    def test_single_weight_becomes_one(self):
        self.assertEqual(normalize_weights({"A": 7}), {"A": 1.0})

    def test_accepts_float_values(self):
        normalized = normalize_weights({"A": 0.5, "B": 1.5})
        self.assertEqual(normalized, {"A": 0.25, "B": 0.75})

    def test_accepts_mapping_proxy(self):
        from types import MappingProxyType

        normalized = normalize_weights(MappingProxyType({"A": 1, "B": 1}))
        self.assertEqual(normalized, {"A": 0.5, "B": 0.5})

    def test_three_equal_weights_sum_to_one(self):
        normalized = normalize_weights({"A": 1, "B": 1, "C": 1})
        self.assertEqual(math.fsum(normalized.values()), 1.0)
        self.assertEqual(sum(normalized.values()), 1.0)

    def test_tiny_weights_do_not_underflow(self):
        normalized = normalize_weights({"A": 1e-300, "B": 3e-300})
        self.assertEqual(math.fsum(normalized.values()), 1.0)
        self.assertAlmostEqual(normalized["A"], 0.25, places=15)
        self.assertAlmostEqual(normalized["B"], 0.75, places=15)

    def test_huge_weights_are_scaled(self):
        normalized = normalize_weights({"A": 1e308, "B": 1e308})
        self.assertEqual(normalized, {"A": 0.5, "B": 0.5})
        self.assertEqual(math.fsum(normalized.values()), 1.0)

    def test_negative_weight_raises_with_key(self):
        with self.assertRaises(ConfigError) as context:
            normalize_weights({"A": 10, "B": -5})
        self.assertEqual(context.exception.key, "B")
        self.assertIn("negativo", str(context.exception))
        self.assertIn("B", str(context.exception))

    def test_zero_sum_raises(self):
        with self.assertRaises(ConfigError) as context:
            normalize_weights({"A": 0, "B": 0})
        self.assertIn("soma dos pesos é zero", str(context.exception))

    def test_empty_mapping_raises(self):
        with self.assertRaises(ConfigError):
            normalize_weights({})

    def test_non_numeric_weight_raises_with_key(self):
        with self.assertRaises(ConfigError) as context:
            normalize_weights({"A": 10, "B": "50"})
        self.assertEqual(context.exception.key, "B")
        self.assertIn("numérico", str(context.exception))

    def test_boolean_weight_raises(self):
        with self.assertRaises(ConfigError):
            normalize_weights({"A": True})

    def test_non_finite_weight_raises(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                normalize_weights({"A": bad})

    def test_invalid_key_raises(self):
        with self.assertRaises(ConfigError):
            normalize_weights({"": 1})
        with self.assertRaises(ConfigError):
            normalize_weights({1: 2})  # type: ignore[index]

    def test_non_mapping_raises_type_error(self):
        with self.assertRaises(TypeError):
            normalize_weights([("A", 1)])  # type: ignore[arg-type]

    def test_deterministic(self):
        raw = {"A": 60, "B": 50, "C": 40, "D": 20, "E": 20, "F": 10}
        self.assertEqual(normalize_weights(raw), normalize_weights(dict(raw)))


class WeightsYamlTests(unittest.TestCase):
    def test_default_file_loads_and_normalizes(self):
        config = load_weights_config()
        self.assertEqual(set(config.criteria), set(CRITERIA_ORDER))
        self.assertEqual(math.fsum(config.criteria.values()), 1.0)
        self.assertAlmostEqual(config.criteria["Tecnologias"], 0.30, places=15)
        self.assertAlmostEqual(config.criteria["Cargo"], 0.25, places=15)
        self.assertAlmostEqual(config.criteria["Nível"], 0.20, places=15)
        self.assertAlmostEqual(config.criteria["Modalidade"], 0.10, places=15)
        self.assertAlmostEqual(config.criteria["Localização"], 0.10, places=15)
        self.assertAlmostEqual(config.criteria["Salário"], 0.05, places=15)
        self.assertEqual(config.default_tech_weight, DEFAULT_TECH_WEIGHT)
        self.assertEqual(dict(config.technologies), {})

    def test_arbitrary_values_from_story_are_normalized(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 60
                  Cargo: 50
                  Nível: 40
                  Modalidade: 20
                  Localização: 20
                  Salário: 10
                technologies:
                  Python: 5
                  Docker: 0
                  Rust: 4
                default_tech_weight: 2
                """,
            )
            config = load_weights_config(path)

        self.assertEqual(math.fsum(config.criteria.values()), 1.0)
        self.assertAlmostEqual(config.criteria["Tecnologias"], 0.30, places=15)
        self.assertAlmostEqual(config.criteria["Cargo"], 0.25, places=15)
        self.assertAlmostEqual(config.criteria["Nível"], 0.20, places=15)
        self.assertAlmostEqual(config.criteria["Modalidade"], 0.10, places=15)
        self.assertAlmostEqual(config.criteria["Localização"], 0.10, places=15)
        self.assertAlmostEqual(config.criteria["Salário"], 0.05, places=15)
        self.assertEqual(config.technologies["Python"], 5)
        self.assertEqual(config.technologies["Docker"], 0)
        self.assertEqual(config.technologies["Rust"], 4)
        self.assertEqual(config.default_tech_weight, 2)

    def test_flat_format_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                Tecnologias: 60
                Cargo: 50
                Nível: 40
                Modalidade: 20
                Localização: 20
                Salário: 10
                technologies:
                  Python: 5
                default_tech_weight: 3
                """,
            )
            config = load_weights_config(path)

        self.assertEqual(math.fsum(config.criteria.values()), 1.0)
        self.assertAlmostEqual(config.criteria["Tecnologias"], 0.30, places=15)
        self.assertEqual(config.technologies["Python"], 5)
        self.assertEqual(config.default_tech_weight, 3)

    def test_criterion_aliases_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  stack: 50
                  titulo: 25
                  senioridade: 15
                  modelo: 5
                  regiao: 4
                  salary: 1
                """,
            )
            config = load_weights_config(path)

        self.assertAlmostEqual(config.criteria["Tecnologias"], 0.50, places=15)
        self.assertAlmostEqual(config.criteria["Cargo"], 0.25, places=15)
        self.assertAlmostEqual(config.criteria["Nível"], 0.15, places=15)
        self.assertAlmostEqual(config.criteria["Modalidade"], 0.05, places=15)
        self.assertAlmostEqual(config.criteria["Localização"], 0.04, places=15)
        self.assertAlmostEqual(config.criteria["Salário"], 0.01, places=15)

    def test_tech_lookup_is_case_insensitive_with_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 50
                  Cargo: 20
                  Nível: 10
                  Modalidade: 10
                  Localização: 5
                  Salário: 5
                technologies:
                  Python: 5
                  Node.js: 3
                default_tech_weight: 2
                """,
            )
            config = load_weights_config(path)

        self.assertEqual(config.tech_weight("python"), 5)
        self.assertEqual(config.tech_weight("PYTHON"), 5)
        self.assertEqual(config.tech_weight("Node.js"), 3)
        self.assertEqual(config.tech_weight("node.js"), 3)
        self.assertEqual(config.tech_weight("Go"), 2)

    def test_criterion_lookup_accepts_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 1
                  Cargo: 1
                  Nível: 1
                  Modalidade: 1
                  Localização: 1
                  Salário: 1
                """,
            )
            config = load_weights_config(path)

        self.assertAlmostEqual(config.criterion("stack"), 1 / 6, places=15)
        self.assertAlmostEqual(config.criterion("Nivel"), 1 / 6, places=15)
        self.assertAlmostEqual(config.criterion("salário"), 1 / 6, places=15)
        with self.assertRaises(ConfigError):
            config.criterion("Foo")

    def test_technologies_can_be_omitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 1
                  Cargo: 1
                  Nível: 1
                  Modalidade: 1
                  Localização: 1
                  Salário: 1
                """,
            )
            config = load_weights_config(path)

        self.assertEqual(dict(config.technologies), {})
        self.assertEqual(config.default_tech_weight, DEFAULT_TECH_WEIGHT)

    def test_defaults_are_not_cwd_dependent(self):
        old_cwd = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                os.chdir(tmp)
                config = load_weights_config()
                self.assertAlmostEqual(config.criteria["Tecnologias"], 0.30, places=15)
        finally:
            os.chdir(old_cwd)

    def test_negative_criterion_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 30
                  Cargo: -25
                  Nível: 20
                  Modalidade: 10
                  Localização: 10
                  Salário: 5
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("Cargo", str(context.exception))
        self.assertIn("negativo", str(context.exception))

    def test_zero_total_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 0
                  Cargo: 0
                  Nível: 0
                  Modalidade: 0
                  Localização: 0
                  Salário: 0
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("soma dos pesos é zero", str(context.exception))

    def test_missing_criterion_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 30
                  Cargo: 25
                  Nível: 20
                  Modalidade: 10
                  Localização: 10
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("Salário", str(context.exception))
        self.assertIn("ausentes", str(context.exception))

    def test_unknown_criterion_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 30
                  Cargo: 25
                  Nível: 20
                  Modalidade: 10
                  Localização: 10
                  Salário: 5
                  Bonificação: 100
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("Bonificação", str(context.exception))
        self.assertIn("desconhecida", str(context.exception))

    def test_duplicate_criterion_alias_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 30
                  stack: 25
                  Cargo: 20
                  Nível: 10
                  Modalidade: 10
                  Localização: 5
                  Salário: 5
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("definido mais de uma vez", str(context.exception))

    def test_non_numeric_criterion_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 30
                  Cargo: vinte e cinco
                  Nível: 20
                  Modalidade: 10
                  Localização: 10
                  Salário: 5
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("Cargo", str(context.exception))
        self.assertIn("numérico", str(context.exception))

    def test_boolean_criterion_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 30
                  Cargo: yes
                  Nível: 20
                  Modalidade: 10
                  Localização: 10
                  Salário: 5
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("Cargo", str(context.exception))

    def test_tech_weight_out_of_range_rejected(self):
        for invalid in (-1, 6):
            with self.subTest(invalid=invalid):
                with tempfile.TemporaryDirectory() as tmp:
                    path = _write(
                        Path(tmp),
                        f"""
                        version: 1
                        criteria:
                          Tecnologias: 30
                          Cargo: 25
                          Nível: 20
                          Modalidade: 10
                          Localização: 10
                          Salário: 5
                        technologies:
                          Python: {invalid}
                        """,
                    )
                    with self.assertRaises(ConfigSchemaError) as context:
                        load_weights_config(path)
                self.assertIn("0..5", str(context.exception))
                self.assertIn("Python", str(context.exception))

    def test_non_integer_tech_weight_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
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
                  Python: 3.5
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("inteiro", str(context.exception))

    def test_boolean_tech_weight_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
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
                  Python: true
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("booleano", str(context.exception))

    def test_duplicate_tech_names_case_insensitive_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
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
                  python: 3
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("duplicada", str(context.exception))

    def test_unknown_top_level_key_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 30
                  Cargo: 25
                  Nível: 20
                  Modalidade: 10
                  Localização: 10
                  Salário: 5
                threshold: 0.8
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("threshold", str(context.exception))
        self.assertIn("desconhecidas", str(context.exception))

    def test_invalid_version_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 2
                criteria:
                  Tecnologias: 30
                  Cargo: 25
                  Nível: 20
                  Modalidade: 10
                  Localização: 10
                  Salário: 5
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("versão 2", str(context.exception))

    def test_missing_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nao-existe.yaml"
            with self.assertRaises(ConfigFileError) as context:
                load_weights_config(path)
        self.assertIn("não encontrado", str(context.exception))
        self.assertIn(str(path), str(context.exception))

    def test_empty_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), "   \n")
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("vazio", str(context.exception))

    def test_root_must_be_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), "- a\n- b\n")
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("mapa YAML", str(context.exception))

    def test_duplicate_yaml_key_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 30
                  Tecnologias: 25
                  Cargo: 20
                  Nível: 10
                  Modalidade: 10
                  Localização: 5
                  Salário: 5
                """,
            )
            with self.assertRaises(ConfigSyntaxError) as context:
                load_weights_config(path)
        self.assertIn("Tecnologias", str(context.exception))
        self.assertIn("duplicada", str(context.exception))

    def test_syntax_error_points_to_line_and_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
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
                """,
            )
            with self.assertRaises(ConfigSyntaxError) as context:
                load_weights_config(path)
        message = str(context.exception)
        self.assertIn("erro de sintaxe YAML", message)
        self.assertIn("linha 10", message)
        self.assertIn("Chave envolvida: 'technologies'", message)
        self.assertIn("Corrija a sintaxe", message)

    def test_string_path_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 1
                  Cargo: 1
                  Nível: 1
                  Modalidade: 1
                  Localização: 1
                  Salário: 1
                """,
            )
            config = load_weights_config(str(path))
        self.assertEqual(math.fsum(config.criteria.values()), 1.0)

    def test_technologies_not_mapping_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  Tecnologias: 30
                  Cargo: 25
                  Nível: 20
                  Modalidade: 10
                  Localização: 10
                  Salário: 5
                technologies: "Python"
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("technologies", str(context.exception))
        self.assertIn("mapa nome->peso", str(context.exception))

    def test_default_tech_weight_out_of_range_rejected(self):
        for invalid in (-1, 6):
            with self.subTest(invalid=invalid):
                with tempfile.TemporaryDirectory() as tmp:
                    path = _write(
                        Path(tmp),
                        f"""
                        version: 1
                        criteria:
                          Tecnologias: 30
                          Cargo: 25
                          Nível: 20
                          Modalidade: 10
                          Localização: 10
                          Salário: 5
                        default_tech_weight: {invalid}
                        """,
                    )
                    with self.assertRaises(ConfigSchemaError) as context:
                        load_weights_config(path)
                self.assertIn("0..5", str(context.exception))

    def test_criteria_not_mapping_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria:
                  - Tecnologias
                  - Cargo
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("'criteria'", str(context.exception))
        self.assertIn("mapa YAML", str(context.exception))

    def test_empty_criteria_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                criteria: {}
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_weights_config(path)
        self.assertIn("ausentes", str(context.exception))


class ParsersYamlTests(unittest.TestCase):
    def test_default_file_loads_all_profiles(self):
        config = load_parsers_config()
        expected = {
            "Workday",
            "Greenhouse",
            "Taleo",
            "Lever",
            "iCIMS",
            "Resume Matcher",
            "open-resume",
        }
        self.assertEqual(set(config.parsers), expected)
        self.assertEqual(tuple(config.rules), RULE_ORDER)
        for name, profile in config.parsers.items():
            self.assertEqual(tuple(profile.weights), RULE_ORDER)
            self.assertEqual(math.fsum(profile.weights.values()), 1.0)
            self.assertEqual(config.get(name), profile)

    def test_all_named_story_profiles_are_available(self):
        config = load_parsers_config()
        for name in ("Workday", "Greenhouse", "Taleo", "Lever", "iCIMS"):
            self.assertIn(name, config.parsers)
            self.assertEqual(len(config.get(name).weights), len(RULE_ORDER))

    def test_custom_weights_are_normalized(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                parsers:
                  Workday:
                    description: "Perfil de teste"
                    weights:
                      rende_texto: 60
                      uma_coluna_so: 50
                      sem_tabela_caixa_texto: 40
                      cabecalhos_reconheciveis: 20
                      contato_no_corpo: 20
                      datas_consistentes: 10
                  Greenhouse:
                    weights:
                      rende_texto: 1
                      uma_coluna_so: 1
                      sem_tabela_caixa_texto: 1
                      cabecalhos_reconheciveis: 1
                      contato_no_corpo: 1
                      datas_consistentes: 1
                """,
            )
            config = load_parsers_config(path)

        workday = config.get("Workday")
        self.assertEqual(workday.description, "Perfil de teste")
        self.assertAlmostEqual(workday.weights["rende_texto"], 0.30, places=15)
        self.assertAlmostEqual(workday.weights["uma_coluna_so"], 0.25, places=15)
        self.assertAlmostEqual(workday.weights["datas_consistentes"], 0.05, places=15)
        self.assertEqual(math.fsum(workday.weights.values()), 1.0)
        self.assertEqual(math.fsum(config.get("Greenhouse").weights.values()), 1.0)

    def test_get_is_case_insensitive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                parsers:
                  Workday:
                    weights:
                      rende_texto: 1
                      uma_coluna_so: 1
                      sem_tabela_caixa_texto: 1
                      cabecalhos_reconheciveis: 1
                      contato_no_corpo: 1
                      datas_consistentes: 1
                """,
            )
            config = load_parsers_config(path)

        self.assertEqual(config.get("workday").name, "Workday")
        self.assertEqual(config.get("WORKDAY").name, "Workday")
        with self.assertRaises(ConfigError) as context:
            config.get("SuccessFactors")
        self.assertIn("Workday", str(context.exception))

    def test_negative_parser_weight_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                parsers:
                  Workday:
                    weights:
                      rende_texto: -1
                      uma_coluna_so: 1
                      sem_tabela_caixa_texto: 1
                      cabecalhos_reconheciveis: 1
                      contato_no_corpo: 1
                      datas_consistentes: 1
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_parsers_config(path)
        self.assertIn("rende_texto", str(context.exception))
        self.assertIn("negativo", str(context.exception))

    def test_zero_sum_parser_row_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                parsers:
                  Workday:
                    weights:
                      rende_texto: 0
                      uma_coluna_so: 0
                      sem_tabela_caixa_texto: 0
                      cabecalhos_reconheciveis: 0
                      contato_no_corpo: 0
                      datas_consistentes: 0
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_parsers_config(path)
        self.assertIn("soma dos pesos é zero", str(context.exception))

    def test_missing_rule_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                parsers:
                  Workday:
                    weights:
                      rende_texto: 1
                      uma_coluna_so: 1
                      sem_tabela_caixa_texto: 1
                      cabecalhos_reconheciveis: 1
                      contato_no_corpo: 1
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_parsers_config(path)
        self.assertIn("datas_consistentes", str(context.exception))
        self.assertIn("ausentes", str(context.exception))

    def test_unknown_rule_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                parsers:
                  Workday:
                    weights:
                      rende_texto: 1
                      uma_coluna_so: 1
                      sem_tabela_caixa_texto: 1
                      cabecalhos_reconheciveis: 1
                      contato_no_corpo: 1
                      datas_consistentes: 1
                      regra_futura: 1
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_parsers_config(path)
        self.assertIn("regra_futura", str(context.exception))
        self.assertIn("desconhecidas", str(context.exception))

    def test_non_numeric_parser_weight_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                parsers:
                  Workday:
                    weights:
                      rende_texto: alta
                      uma_coluna_so: 1
                      sem_tabela_caixa_texto: 1
                      cabecalhos_reconheciveis: 1
                      contato_no_corpo: 1
                      datas_consistentes: 1
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_parsers_config(path)
        self.assertIn("rende_texto", str(context.exception))
        self.assertIn("numérico", str(context.exception))

    def test_duplicate_parser_name_case_insensitive_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                parsers:
                  Workday:
                    weights:
                      rende_texto: 1
                      uma_coluna_so: 1
                      sem_tabela_caixa_texto: 1
                      cabecalhos_reconheciveis: 1
                      contato_no_corpo: 1
                      datas_consistentes: 1
                  workday:
                    weights:
                      rende_texto: 1
                      uma_coluna_so: 1
                      sem_tabela_caixa_texto: 1
                      cabecalhos_reconheciveis: 1
                      contato_no_corpo: 1
                      datas_consistentes: 1
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_parsers_config(path)
        self.assertIn("duplicado", str(context.exception))

    def test_unknown_parser_key_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                parsers:
                  Workday:
                    weights:
                      rende_texto: 1
                      uma_coluna_so: 1
                      sem_tabela_caixa_texto: 1
                      cabecalhos_reconheciveis: 1
                      contato_no_corpo: 1
                      datas_consistentes: 1
                    active: true
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_parsers_config(path)
        self.assertIn("active", str(context.exception))

    def test_empty_parsers_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), "version: 1\nparsers: {}\n")
            with self.assertRaises(ConfigSchemaError) as context:
                load_parsers_config(path)
        self.assertIn("nenhum perfil", str(context.exception))

    def test_parsers_root_must_be_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), "- a\n")
            with self.assertRaises(ConfigSchemaError) as context:
                load_parsers_config(path)
        self.assertIn("mapa YAML", str(context.exception))

    def test_parsers_missing_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nao-existe.yaml"
            with self.assertRaises(ConfigFileError) as context:
                load_parsers_config(path)
        self.assertIn("não encontrado", str(context.exception))

    def test_parsers_syntax_error_points_to_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                parsers:
                  Workday:
                    weights:
                      rende_texto: 1
                      uma_coluna_so: 1
                      sem_tabela_caixa_texto: 1
                      cabecalhos_reconheciveis: 1
                      contato_no_corpo: 1
                      datas_consistentes: 1
                 Greenhouse:
                    weights:
                      rende_texto: 1
                      uma_coluna_so: 1
                      sem_tabela_caixa_texto: 1
                      cabecalhos_reconheciveis: 1
                      contato_no_corpo: 1
                      datas_consistentes: 1
                """,
            )
            with self.assertRaises(ConfigSyntaxError) as context:
                load_parsers_config(path)
        message = str(context.exception)
        self.assertIn("erro de sintaxe YAML", message)
        self.assertIn("Greenhouse", message)

    def test_parser_weights_not_mapping_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                parsers:
                  Workday:
                    weights: "rende_texto"
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_parsers_config(path)
        self.assertIn("weights", str(context.exception))
        self.assertIn("mapa regra->peso", str(context.exception))

    def test_parser_entry_not_mapping_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                parsers:
                  Workday: "perfil"
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_parsers_config(path)
        self.assertIn("Workday", str(context.exception))
        self.assertIn("deve ser um mapa", str(context.exception))

    def test_parser_description_not_string_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp),
                """
                version: 1
                parsers:
                  Workday:
                    description: 123
                    weights:
                      rende_texto: 1
                      uma_coluna_so: 1
                      sem_tabela_caixa_texto: 1
                      cabecalhos_reconheciveis: 1
                      contato_no_corpo: 1
                      datas_consistentes: 1
                """,
            )
            with self.assertRaises(ConfigSchemaError) as context:
                load_parsers_config(path)
        self.assertIn("description", str(context.exception))
        self.assertIn("texto", str(context.exception))


if __name__ == "__main__":
    unittest.main()

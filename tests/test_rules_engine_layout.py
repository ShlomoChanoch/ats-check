"""Testes da heurística de layout (US-3.2 / F3.2).

Cobrem ``check_single_column`` (``uma_coluna_so``) e
``check_no_tables_or_textboxes`` (``sem_tabela_caixa_texto``) nos três cenários
da história de usuário:

* evidência clara de tabela/colunas (penalidade proporcional e evidências);
* currículo limpo (metadado DOCX sem tabelas: nota 100 para tabelas; coluna
  única só com nota quando há metadado autoritativo);
* caso inconclusivo por texto puro (``score=None``, ``n/d``, com aviso de
  limitação técnica).

Também verificam que ``n/d`` é excluído do denominador da média (F3.6).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from docx import Document

from parser import ParsedDocument, extract_docx
from rules_engine import (
    RuleResult,
    calculate_overall_score,
    canonical_rule_id,
    check_no_tables_or_textboxes,
    check_single_column,
)


def make_docx(path: Path, blocks: list[tuple[str, object]]) -> Path:
    """Cria um .docx a partir de blocos (``"p"``/``"table"``)."""
    document = Document()
    for kind, payload in blocks:
        if kind == "p":
            document.add_paragraph(str(payload))
        elif kind == "table":
            rows = payload  # type: ignore[assignment]
            table = document.add_table(
                rows=len(rows), cols=max(len(row) for row in rows)
            )
            for i, row in enumerate(rows):
                for j, value in enumerate(row):
                    table.cell(i, j).text = str(value)
        else:
            raise AssertionError(f"bloco desconhecido: {kind!r}")
    document.save(path)
    return path


def doc_with(
    raw_text: str, metadata: dict | None = None, source: str = "txt"
) -> ParsedDocument:
    """Monta um ParsedDocument mínimo para as checagens de layout."""
    return ParsedDocument(
        raw_text=raw_text,
        normalized_text=" ".join(raw_text.split()),
        source_type=source,
        metadata=dict(metadata or {}),
    )


def multi_column_text(lines: int = 4) -> str:
    """Texto com ``lines`` linhas em duas colunas separadas por 4+ espaços."""
    rows = [
        "Engenharia de Software      experiência em back-end",
        "Kubernetes                  orquestração de containers",
        "Terraform                   infraestrutura como código",
        "Observabilidade             métricas e logs",
        "FinOps                     custos em cloud",
    ]
    return "\n".join(rows[:lines])


class CheckSingleColumnTests(unittest.TestCase):
    def test_metadata_one_column_returns_100_with_positive_evidence(self):
        result = check_single_column(
            doc_with(
                "Currículo em uma coluna.\nLinha normal de prosa sem separadores.\n",
                {"column_count": 1},
            )
        )

        self.assertEqual(result.score, 100)
        self.assertEqual(result.status, "ok")
        self.assertIn("1 coluna", result.explanation)
        self.assertIn("Metadado", result.explanation)

    def test_metadata_two_and_three_columns_apply_proportional_penalty(self):
        # Cada coluna extra além da primeira custa 30 pontos.
        for columns, expected in ((2, 70), (3, 40)):
            with self.subTest(columns=columns):
                result = check_single_column(
                    doc_with("texto qualquer\noutra linha\n", {"column_count": columns})
                )

                self.assertEqual(result.score, expected)
                self.assertIn(f"{columns} colunas", result.explanation)
                self.assertIn(f"-{30 * (columns - 1)} pts", result.explanation)

    def test_layout_metadata_is_accepted(self):
        self.assertEqual(
            check_single_column(doc_with("texto\n", {"layout": "single"})).score,
            100,
        )
        self.assertEqual(
            check_single_column(doc_with("texto\n", {"layout": "multi_column"})).score,
            70,
        )

    def test_invalid_column_metadata_returns_nd(self):
        result = check_single_column(doc_with("texto\n", {"column_count": 0}))

        self.assertIsNone(result.score)
        self.assertEqual(result.status, "n/d")
        self.assertIn("inválido", result.explanation)

    def test_three_column_lines_lower_score_and_list_evidence(self):
        result = check_single_column(doc_with(multi_column_text(4)))

        self.assertEqual(result.score, 20)  # 100 - 4 x 20
        self.assertEqual(result.status, "alerta")
        self.assertIn("4 linhas", result.explanation)
        self.assertIn("linha 1", result.explanation)
        self.assertIn("Penalidade", result.explanation)

    def test_two_column_lines_are_weak_evidence_and_return_nd(self):
        result = check_single_column(doc_with(multi_column_text(2)))

        self.assertIsNone(result.score)
        self.assertEqual(result.status, "n/d")
        self.assertIn("Sinais fracos", result.explanation)
        self.assertIn("linha 1", result.explanation)

    def test_clean_text_without_metadata_returns_nd(self):
        result = check_single_column(
            doc_with(
                "CURRÍCULO\n"
                "Engenheiro de nuvem com foco em automação e observabilidade.\n"
                "Experiência em Kubernetes, Terraform e CI/CD.\n"
                "Formação em Ciência da Computação.\n"
            )
        )

        self.assertIsNone(result.score)
        self.assertEqual(result.status, "n/d")
        self.assertIn("não garante layout de coluna única", result.explanation)
        self.assertIn("limitação técnica", result.explanation)
        self.assertIn("n/d", result.explanation)

    def test_uses_raw_text_not_normalized_text(self):
        # O texto normalizado perde tabs/espaços; a checagem tem de olhar raw.
        raw = (
            "Coluna A de Teste\tColuna B\tColuna C\n"
            "Linha Um de Teste\tLinha Dois\tLinha Três\n"
        )
        document = ParsedDocument(
            raw_text=raw,
            normalized_text=" ".join(raw.split()),
            source_type="pdf",
        )

        result = check_single_column(document)

        # 3 linhas de evidência fraca? Aqui há 2 linhas com 3 blocos: fraco -> n/d.
        self.assertIsNone(result.score)
        self.assertIn("Sinais fracos", result.explanation)

        strong = ParsedDocument(
            raw_text=(
                "Coluna A de Teste\tColuna B\tColuna C\n"
                "Linha Um de Teste\tLinha Dois\tLinha Três\n"
                "Linha Quatro de Teste\tLinha Cinco\tLinha Seis\n"
                "Linha Sete de Teste\tLinha Oito\tLinha Nove\n"
            ),
            normalized_text="Coluna A de Teste Coluna B Coluna C Linha Um de Teste Linha Dois Linha Três Linha Quatro de Teste Linha Cinco Linha Seis Linha Sete de Teste Linha Oito Linha Nove",
            source_type="pdf",
        )
        strong_result = check_single_column(strong)

        self.assertEqual(strong_result.score, 20)  # 100 - 4 x 20
        self.assertIn("4 linhas", strong_result.explanation)

    def test_empty_text_returns_nd(self):
        result = check_single_column(doc_with("   \n\t\n"))

        self.assertIsNone(result.score)
        self.assertEqual(result.status, "n/d")
        self.assertIn("vazio", result.explanation)

    def test_docx_without_column_metadata_is_nd_not_fake_100(self):
        # O currículo real não deve ser versionado; o teste usa um .docx
        # sintético mínimo para garantir o comportamento em CI limpo.
        with tempfile.TemporaryDirectory() as tmp:
            path = make_docx(
                Path(tmp) / "cv.docx",
                [
                    ("p", "Resumo profissional"),
                    (
                        "p",
                        "Desenvolvedor backend com experiência em Python e Terraform.",
                    ),
                    ("p", "Formação em Ciência da Computação."),
                ],
            )
            document = extract_docx(path)

        result = check_single_column(document)

        self.assertIsNone(result.score)
        self.assertEqual(result.status, "n/d")
        self.assertIn("n/d", result.explanation)


class CheckNoTablesOrTextboxesTests(unittest.TestCase):
    def test_pipe_table_applies_proportional_penalty_and_lists_evidence(self):
        text = "Habilidade | Nível | Ano\nPython | Avançado | 2024\nSQL | Intermediário | 2023\nDocker | Básico | 2022"

        result = check_no_tables_or_textboxes(doc_with(text))

        self.assertEqual(result.score, 55)  # 4 x 15, teto MAX_PIPE_PENALTY=45
        self.assertIn("4 linha(s) com pipes", result.explanation)
        self.assertIn("linha 1", result.explanation)
        self.assertIn("e mais 1 linha(s)", result.explanation)
        self.assertIn("-45 pts", result.explanation)
        self.assertIn("Nota 55/100", result.explanation)

    def test_tabs_between_blocks_apply_penalty(self):
        text = "Nome\tCargo\tEmpresa\nAna Engenheiro\tBackend\tAcme\n"

        result = check_no_tables_or_textboxes(doc_with(text))

        self.assertEqual(result.score, 80)  # 100 - 2 x 10
        self.assertIn("2 linha(s) com tabulação", result.explanation)

    def test_four_space_columns_apply_penalty(self):
        text = (
            "Engenharia de Software      experiência em back-end\n"
            "Kubernetes                  orquestração de containers\n"
            "Terraform                   infraestrutura como código\n"
        )

        result = check_no_tables_or_textboxes(doc_with(text))

        self.assertEqual(result.score, 60)  # 3 x 15, teto MAX_SPACE_PENALTY=40
        self.assertIn(
            "3 linha(s) com colunas separadas por 4+ espaços", result.explanation
        )

    def test_mixed_evidence_is_proportional_and_clamped_to_zero(self):
        text = "Habilidade | Nível | Ano\nPython | Avançado | 2024\nSQL | Intermediário | 2023\nDocker | Básico | 2022\nNome\tCargo\tEmpresa\nAna Engenheiro\tBackend\tAcme\nEngenharia de Software      experiência em back-end\nKubernetes                  orquestração de containers\nTerraform                   infraestrutura como código\nObservabilidade             métricas e logs"

        result = check_no_tables_or_textboxes(doc_with(text))

        # 4 pipes (teto 45) + 2 tabs (20) + 4 spaces (teto 40) = 105 -> 0.
        self.assertEqual(result.score, 0)
        self.assertGreaterEqual(result.score, 0)
        self.assertIn("Penalidade proporcional", result.explanation)

    def test_docx_metadata_table_count_penalty_is_proportional(self):
        result = check_no_tables_or_textboxes(
            doc_with(
                "Parágrafo limpo sem sinais de tabela.\nOutro parágrafo.\n",
                {"table_count": 2},
                source="docx",
            )
        )

        self.assertEqual(result.score, 60)  # 100 - 2 x 20
        self.assertIn("2 tabela(s)", result.explanation)
        self.assertIn("table_count=2", result.explanation)

    def test_textbox_metadata_penalty_is_capped(self):
        result = check_no_tables_or_textboxes(
            doc_with(
                "Texto sem tabela.\n",
                {"textbox_count": 10},
                source="docx",
            )
        )

        # 10 caixas x 20 = 200, teto 40.
        self.assertEqual(result.score, 60)
        self.assertIn("10 caixa(s) de texto", result.explanation)

    def test_docx_with_zero_tables_is_positive_evidence(self):
        result = check_no_tables_or_textboxes(
            doc_with(
                "Apenas parágrafos.\nNenhuma tabela neste currículo.\n",
                {"table_count": 0},
                source="docx",
            )
        )

        self.assertEqual(result.score, 100)
        self.assertEqual(result.status, "ok")
        self.assertIn("table_count=0", result.explanation)
        self.assertIn("nenhuma tabela declarada", result.explanation.lower())

    def test_docx_missing_metadata_and_clean_text_returns_nd(self):
        result = check_no_tables_or_textboxes(
            doc_with(
                "Parágrafo sem sinais de tabela.\n",
                source="docx",
            )
        )

        self.assertIsNone(result.score)
        self.assertEqual(result.status, "n/d")
        self.assertIn("ausente", result.explanation)
        self.assertIn("n/d", result.explanation)

    def test_pdf_clean_text_is_100_with_caveat(self):
        result = check_no_tables_or_textboxes(
            doc_with(
                "Currículo em texto corrido.\n"
                "Sem tabelas, sem tabulações e sem colunas largas.\n",
                source="pdf",
            )
        )

        self.assertEqual(result.score, 100)
        self.assertIn("PDF", result.explanation)
        self.assertIn("podem não deixar marcas", result.explanation)

    def test_separator_row_without_content_is_not_a_table(self):
        result = check_no_tables_or_textboxes(
            doc_with(
                "Habilidade | Nível | Ano\n---|--- |---\nPython | Avançado | 2024\n"
            )
        )

        # A linha de separação não tem conteúdo alfanumérico; as duas linhas
        # de pipe restantes são evidência legítima (2 x 15 = 30).
        self.assertEqual(result.score, 70)
        self.assertIn("2 linha(s) com pipes", result.explanation)

    def test_single_pipe_in_prose_is_not_penalty(self):
        result = check_no_tables_or_textboxes(
            doc_with("O layout usa | para separar seções, mas não é tabela.\n")
        )

        self.assertEqual(result.score, 100)

    def test_empty_text_returns_nd(self):
        result = check_no_tables_or_textboxes(doc_with(" \n\t\n"))

        self.assertIsNone(result.score)
        self.assertEqual(result.status, "n/d")
        self.assertIn("vazio", result.explanation)

    def test_real_docx_with_table_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_docx(
                Path(tmp) / "cv_tabela.docx",
                [
                    ("p", "Resumo profissional"),
                    (
                        "table",
                        [
                            ["Habilidade", "Nível"],
                            ["Python", "Avançado"],
                            ["SQL", "Intermediário"],
                        ],
                    ),
                    ("p", "Formação em Ciência da Computação."),
                ],
            )
            document = extract_docx(path)
            result = check_no_tables_or_textboxes(document)

        self.assertLess(result.score, 100)
        self.assertIn("table_count", result.explanation)
        self.assertGreaterEqual(result.score, 0)

    def test_real_docx_without_table_is_100(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_docx(
                Path(tmp) / "cv_limpo.docx",
                [
                    ("p", "Resumo profissional"),
                    ("p", "Engenheiro de nuvem com foco em automação."),
                    ("p", "Formação em Ciência da Computação."),
                ],
            )
            document = extract_docx(path)
            result = check_no_tables_or_textboxes(document)

        self.assertEqual(result.score, 100)
        self.assertEqual(result.status, "ok")
        self.assertIn("table_count=0", result.explanation)


class NdExcludedFromAverageTests(unittest.TestCase):
    def test_nd_does_not_count_as_zero_in_overall(self):
        results = [
            check_single_column(doc_with("texto limpo sem metadado\n")),
            check_no_tables_or_textboxes(
                doc_with(
                    "Habilidade | Nível\nPython | Avançado\n",
                    {"table_count": 0},
                    source="docx",
                )
            ),
        ]

        # uma_coluna_so = n/d; sem_tabela_caixa_texto = 100 (table_count=0).
        # A média inclui apenas a nota mensurável: 100, não 50.
        self.assertEqual(results[0].score, None)
        self.assertEqual(results[1].score, 100)
        self.assertEqual(calculate_overall_score(results), 100)

    def test_nd_does_not_penalize_mixed_scores(self):
        results = [
            check_single_column(doc_with("texto limpo sem metadado\n")),
            check_no_tables_or_textboxes(
                doc_with(
                    "Parágrafo limpo sem sinais de tabela.\nOutro parágrafo.\n",
                    {"table_count": 2},
                    source="docx",
                )
            ),
        ]

        # 60 de sem_tabela_caixa_texto; uma_coluna_so fica fora da média.
        self.assertEqual(calculate_overall_score(results), 60)


class LayoutScenarioSpecTests(unittest.TestCase):
    def test_pdf_without_conclusive_evidence_returns_nd_with_warning(self):
        # Cenário do gherkin: PDF extraído sem evidências conclusivas de
        # múltiplas colunas e sem metadados de coordenadas deve ser n/d,
        # com aviso de que a checagem por texto puro não garante coluna única.
        result = check_single_column(
            doc_with(
                "Currículo em texto corrido, sem tabs e sem blocos largos.\\n"
                "Uma linha de prosa comum para o teste de volume.\\n",
                source="pdf",
            )
        )

        self.assertIsNone(result.score)
        self.assertEqual(result.status, "n/d")
        self.assertIn("não garante layout de coluna única", result.explanation)
        self.assertIn("limitação técnica", result.explanation)

    def test_docx_table_count_alias_is_recognized(self):
        # A especificação menciona docx_table_count como metadado de extração.
        result = check_no_tables_or_textboxes(
            doc_with("Parágrafo limpo.\\n", {"docx_table_count": 2}, source="docx")
        )

        self.assertEqual(result.score, 60)  # 100 - 2 x 20
        self.assertIn("2 tabela(s)", result.explanation)
        self.assertIn("table_count=2", result.explanation)

    def test_textbox_metadata_on_pdf_penalizes(self):
        result = check_no_tables_or_textboxes(
            doc_with("Texto limpo.\\n", {"textbox_count": 2}, source="pdf")
        )

        self.assertEqual(result.score, 60)  # 100 - 2 x 20
        self.assertIn("2 caixa(s) de texto", result.explanation)

    def test_canonical_rule_id_maps_function_names(self):
        self.assertEqual(canonical_rule_id("check_single_column"), "uma_coluna_so")
        self.assertEqual(
            canonical_rule_id("check_no_tables_or_textboxes"),
            "sem_tabela_caixa_texto",
        )

    def test_function_name_ids_aggregate_by_canonical_id(self):
        # Resultados vindos das funções (id da função) devem casar com as
        # chaves canônicas da matriz de pesos e não serem ignorados.
        results = [
            RuleResult("check_single_column", "Uma coluna só", None, "n/d"),
            RuleResult("check_no_tables_or_textboxes", "Sem tabela", 80, "teste"),
        ]

        # uma_coluna_so é n/d (fora da média); sem_tabela_caixa_texto vale 80.
        self.assertEqual(calculate_overall_score(results), 80)


if __name__ == "__main__":
    unittest.main()

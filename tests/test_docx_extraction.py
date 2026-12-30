"""Testes da extração de currículos em DOCX (US-2.2 / F2.2).

Cobrem a ordenação documental de parágrafos e tabelas (inclusive tabelas
intercaladas e aninhadas), o metadado de tabelas, a normalização e os erros
de entrada. Roda com ``python -m unittest discover -s tests -v``.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from docx import Document

from src.parser import ParsedDocument, extract_docx, normalize_text

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_CV = REPO_ROOT / "data" / "input" / "cv.docx"


def make_docx(path: Path, blocks: list[tuple[str, object]]) -> Path:
    """Cria um .docx a partir de blocos ("p"|"empty"|"table", conteúdo)."""
    document = Document()
    for kind, payload in blocks:
        if kind == "p":
            document.add_paragraph(str(payload))
        elif kind == "empty":
            document.add_paragraph("")
        elif kind == "table":
            rows = payload  # type: ignore[assignment]
            table = document.add_table(rows=len(rows), cols=max(len(r) for r in rows))
            for i, row in enumerate(rows):
                for j, value in enumerate(row):
                    table.cell(i, j).text = str(value)
        else:
            raise AssertionError(f"bloco desconhecido: {kind!r}")
    document.save(path)
    return path


def assert_lines_in_order(
    testcase: unittest.TestCase, text: str, lines: list[str]
) -> None:
    """Garante que cada linha aparece em ``text`` na ordem informada."""
    position = 0
    for line in lines:
        index = text.find(line, position)
        testcase.assertNotEqual(
            index,
            -1,
            f"linha ausente ou fora de ordem: {line!r}",
        )
        position = index + len(line)


class DocxExtractionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_paragrafos_e_tabela_sao_extraidos_na_ordem(self) -> None:
        path = make_docx(
            self.dir / "cv.docx",
            [
                ("p", "Resumo profissional"),
                ("p", "Desenvolvedor backend com 8 anos de experiência."),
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

        expected = [
            "Resumo profissional",
            "Desenvolvedor backend com 8 anos de experiência.",
            "Habilidade | Nível",
            "Python | Avançado",
            "SQL | Intermediário",
            "Formação em Ciência da Computação.",
        ]
        self.assertEqual(document.raw_text.splitlines(), expected)
        assert_lines_in_order(self, document.normalized_text, expected)

        self.assertEqual(document.source_type, "docx")
        self.assertEqual(document.metadata["table_count"], 1)
        self.assertTrue(document.metadata["has_tables"])
        self.assertEqual(document.metadata["paragraph_count"], 3)
        self.assertEqual(document.alerts, [])

    def test_tabelas_intermedias_nao_sao_movidas_para_o_fim(self) -> None:
        path = make_docx(
            self.dir / "cv.docx",
            [
                ("p", "Resumo"),
                ("table", [["Tabela A"]]),
                ("p", "Bloco do meio"),
                ("table", [["Tabela B"]]),
                ("p", "Fim"),
            ],
        )

        document = extract_docx(path)

        self.assertEqual(
            document.raw_text.splitlines(),
            ["Resumo", "Tabela A", "Bloco do meio", "Tabela B", "Fim"],
        )
        self.assertEqual(document.metadata["table_count"], 2)
        self.assertTrue(document.metadata["has_tables"])

    def test_paragrafos_vazios_nao_criam_linhas_vazias(self) -> None:
        path = make_docx(
            self.dir / "cv.docx",
            [("p", "Inicio"), ("empty", ""), ("p", "Fim")],
        )

        document = extract_docx(path)

        self.assertEqual(document.raw_text.splitlines(), ["Inicio", "Fim"])
        self.assertNotIn("\n\n", document.raw_text)

    def test_tabela_aninhada_e_levanta_no_lugar_certo(self) -> None:
        path = self.dir / "cv.docx"
        document = Document()
        document.add_paragraph("Antes")
        table = document.add_table(rows=1, cols=1)
        table.cell(0, 0).text = "principal"
        nested = table.cell(0, 0).add_table(rows=1, cols=1)
        nested.cell(0, 0).text = "aninhada"
        document.add_paragraph("Depois")
        document.save(path)

        extracted = extract_docx(path)

        self.assertEqual(
            extracted.raw_text.splitlines(),
            ["Antes", "principal aninhada", "Depois"],
        )
        self.assertEqual(extracted.metadata["table_count"], 2)

    def test_sem_tabelas_registra_table_count_zero(self) -> None:
        path = make_docx(
            self.dir / "cv.docx",
            [("p", "Apenas parágrafos"), ("p", "Sem tabelas aqui.")],
        )

        extracted = extract_docx(path)

        self.assertEqual(extracted.metadata["table_count"], 0)
        self.assertFalse(extracted.metadata["has_tables"])
        self.assertEqual(extracted.metadata["has_tables"], False)

    def test_documento_sem_texto_gera_alerta(self) -> None:
        path = make_docx(self.dir / "cv.docx", [("empty", "")])

        extracted = extract_docx(path)

        self.assertEqual(extracted.raw_text, "")
        self.assertEqual(extracted.normalized_text, "")
        self.assertEqual(len(extracted.alerts), 1)
        self.assertIn("sem texto", extracted.alerts[0].lower())

    def test_normalizacao_preserva_acentos_e_e_idempotente(self) -> None:
        raw = "Experiência   em   Python\r\nFormação  em  Sistemas\r\n"
        once = normalize_text(raw)

        self.assertIn("Experiência em Python", once)
        self.assertIn("Formação em Sistemas", once)
        self.assertEqual(normalize_text(once), once)

    def test_aceita_caminho_string_e_extensao_maiuscula(self) -> None:
        path = make_docx(
            self.dir / "CURRICULO.DOCX",
            [("p", "Conteúdo em maiúsculas")],
        )

        extracted = extract_docx(str(path))

        self.assertIsInstance(extracted, ParsedDocument)
        self.assertIn("Conteúdo em maiúsculas", extracted.raw_text)

    def test_arquivo_inexistente(self) -> None:
        from src.exceptions import FileNotFoundAppError

        with self.assertRaises(FileNotFoundAppError):
            extract_docx(self.dir / "nao-existe.docx")

    def test_arquivo_vazio(self) -> None:
        from src.exceptions import EmptyFileError

        path = self.dir / "vazio.docx"
        path.write_bytes(b"")

        with self.assertRaises(EmptyFileError):
            extract_docx(path)

    def test_extensao_nao_suportada(self) -> None:
        from src.exceptions import UnsupportedFormatError

        path = self.dir / "curriculo.pdf"
        path.write_bytes(b"%PDF-1.7\n% conteudo fake\n")

        with self.assertRaises(UnsupportedFormatError):
            extract_docx(path)

    def test_docx_corrompido(self) -> None:
        from src.exceptions import InvalidDocumentError

        path = self.dir / "corrompido.docx"
        path.write_bytes(b"isto nao e um zip docx")

        with self.assertRaises(InvalidDocumentError):
            extract_docx(path)

    def test_extracao_e_deterministica(self) -> None:
        path = make_docx(
            self.dir / "cv.docx",
            [
                ("p", "Resumo"),
                ("table", [["Skill", "Nível"], ["Python", "Avançado"]]),
                ("p", "Fim"),
            ],
        )

        first = extract_docx(path)
        second = extract_docx(path)

        self.assertEqual(first.raw_text, second.raw_text)
        self.assertEqual(first.normalized_text, second.normalized_text)
        self.assertEqual(first.metadata, second.metadata)

    @unittest.skipUnless(REAL_CV.exists(), "currículo de exemplo não encontrado")
    def test_curriculo_real_preserva_ordem_de_paragrafos(self) -> None:
        document = extract_docx(REAL_CV)
        source = Document(REAL_CV)

        self.assertTrue(document.raw_text)
        self.assertEqual(document.metadata["table_count"], len(source.tables))

        # Parágrafos do corpo aparecem na ordem, mesmo com tabelas intercaladas.
        position = 0
        for paragraph in source.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            index = document.raw_text.find(text, position)
            self.assertNotEqual(
                index,
                -1,
                f"parágrafo fora de ordem ou ausente: {text[:80]!r}",
            )
            position = index + len(text)


if __name__ == "__main__":
    unittest.main()

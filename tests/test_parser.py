"""Testes unitários da ingestão de descrições de vagas (US-2.3 / F2.3).

Roda com a biblioteca padrão: ``python3 -m unittest discover -s tests -v``.
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.parser import load_job_description


class JobDescriptionIngestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write(self, name: str, content: str | bytes, encoding: str = "utf-8") -> Path:
        path = self.dir / name
        if isinstance(content, str):
            path.write_bytes(content.encode(encoding))
        else:
            path.write_bytes(content)
        return path

    def load(self, path: Path) -> tuple[str, str]:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            text = load_job_description(path)
        return text, stderr.getvalue()

    def test_txt_utf8_preserves_accents_and_line_structure(self) -> None:
        content = (
            "Analista de Sistemas\n"
            "\n"
            "Requisitos:\n"
            "- Python, SQL e experiência com AWS\n"
            "Experiência em Português acentuado: relação, órgão, coração\n"
        )
        text, stderr = self.load(self.write("vaga.txt", content))

        self.assertEqual(text, content.strip("\n"))
        self.assertIn("Experiência", text)
        self.assertIn("órgão", text)
        self.assertIn("coração", text)
        self.assertEqual(stderr, "")

    def test_markdown_cleanup_keeps_technical_tokens(self) -> None:
        content = (
            "# Analista de Dados (Pleno) — Remote\n"
            "\n"
            "## Requisitos\n"
            "- **Python 3.11** e `pandas` para análise de dados\n"
            "- APIs em **C#** e **.NET 8**, com **Node.js** no front-end\n"
            "- Pipelines **CI/CD** e experiência com **C++**\n"
            "- Trabalho com `TypeScript` e SQL avançado\n"
        )
        text, _ = self.load(self.write("vaga.md", content))

        self.assertFalse(any(line.startswith("#") for line in text.splitlines()))
        self.assertNotIn("**", text)
        self.assertNotIn("`", text)
        for token in (
            "C#",
            ".NET",
            "Node.js",
            "CI/CD",
            "C++",
            "Python",
            "pandas",
            "TypeScript",
        ):
            self.assertIn(token, text)
        self.assertIn("Analista de Dados (Pleno) — Remote", text)

    def test_hash_in_csharp_is_preserved(self) -> None:
        content = "# C# e .NET\nRequisitos\n"
        text, _ = self.load(self.write("vaga.md", content))
        self.assertEqual(text.splitlines()[0], "C# e .NET")
        self.assertIn("C#", text)

    def test_preprocessor_directive_is_not_a_heading(self) -> None:
        content = "#include <iostream>\n#define MAXIMO 10\nint main() { return 0; }\n"
        text, _ = self.load(self.write("vaga.txt", content))
        self.assertTrue(text.startswith("#include <iostream>"))
        self.assertIn("#define MAXIMO 10", text)

    def test_heading_without_space_and_closing_hashes(self) -> None:
        content = "#Título da Vaga ##\nConteúdo\n"
        text, _ = self.load(self.write("vaga.md", content))
        self.assertIn("Título da Vaga", text)
        self.assertNotIn("#Título", text)

    def test_links_images_and_code_become_visible_text(self) -> None:
        content = (
            "# Vaga\n"
            "**Node.js** e `Python` — "
            "[portfólio](https://exemplo.com/portfolio) e ![logo](logo.png)\n"
        )
        text, _ = self.load(self.write("vaga.md", content))
        self.assertIn("Node.js e Python — portfólio e logo", text)
        self.assertNotIn("https://", text)
        self.assertNotIn("logo.png", text)

    def test_crlf_and_utf8_bom_are_normalized(self) -> None:
        path = self.dir / "vaga.md"
        path.write_bytes(b"\xef\xbb\xbf" + "Título\r\n\r\nRequisitos\r\n".encode())
        text, _ = self.load(path)
        self.assertEqual(text, "Título\n\nRequisitos")

    def test_cp1252_fallback_warns_and_preserves_accents(self) -> None:
        content = "Currículo: Experiência em C# e C++\n"
        text, stderr = self.load(self.write("vaga.txt", content, encoding="cp1252"))
        self.assertEqual(text, content.strip("\n"))
        self.assertIn("cp1252", stderr.lower())
        self.assertIn("Experiência", text)
        self.assertIn("C#", text)

    def test_latin1_fallback_warns_and_drops_undefined_control_byte(self) -> None:
        # 0x81 é indefinido em cp1252, então força o fallback explícito para
        # latin-1; o byte vira U+0081, um caractere de controle que não deve
        # chegar ao texto final nem ao matcher.
        content = "Vaga: Analista de Dados - C# e C++\n"
        path = self.dir / "vaga_latin1.txt"
        path.write_bytes(content.encode("latin-1") + b"\x81")
        text, stderr = self.load(path)
        self.assertEqual(text, content.strip("\n"))
        self.assertIn("latin-1", stderr.lower())
        self.assertNotIn("\x81", text)
        self.assertIn("C#", text)
        self.assertIn("C++", text)

    def test_empty_and_whitespace_only_files_are_rejected(self) -> None:
        for name, payload in (
            ("vazia.txt", b""),
            ("sobranco.txt", b"  \n\t\n"),
            ("somente_markdown.md", b"##\n\n---\n"),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.load(self.write(name, payload))

    def test_binary_files_are_rejected(self) -> None:
        cases = {
            "falso.png.txt": b"\x89PNG\r\n\x1a\n" + b"\x00\x01\x02\x03",
            "falso.pdf.md": b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n",
            "falso.docx.txt": b"PK\x03\x04" + b"\x00" * 64,
            "nulos.txt": b"texto\x00bin\xc3\xa1rio",
        }
        for name, payload in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.load(self.write(name, payload))

    def test_unsupported_extension_is_rejected(self) -> None:
        path = self.write("vaga.pdf", "conteúdo\n")
        with self.assertRaises(ValueError) as ctx:
            self.load(path)
        self.assertIn("extensão", str(ctx.exception).lower())

    def test_missing_file_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_job_description(self.dir / "nao-existe.txt")

    def test_excess_blank_lines_are_collapsed(self) -> None:
        content = "Seção A\n\n\n\nSeção B\n"
        text, _ = self.load(self.write("vaga.md", content))
        self.assertEqual(text, "Seção A\n\nSeção B")

    def test_markdown_extension_is_accepted(self) -> None:
        text, _ = self.load(self.write("vaga.markdown", "# Vaga\nConteúdo\n"))
        self.assertEqual(text, "Vaga\nConteúdo")

    def test_trailing_whitespace_on_lines_is_removed(self) -> None:
        content = "Linha com espaço   \nOutra linha\t\n"
        text, _ = self.load(self.write("vaga.txt", content))
        self.assertEqual(text, "Linha com espaço\nOutra linha")


if __name__ == "__main__":
    unittest.main()

"""Testes de extração de PDF (F2.1 / US-2.1)."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import cli
from src.exceptions import (
    EmptyFileError,
    EncryptedPDFError,
    FileNotFoundAppError,
    InvalidFileError,
    UnsupportedFormatError,
)
from src.parser import extract_pdf, normalize_text

FIXTURES = Path(__file__).resolve().parent / "fixtures"
VALID_PDF = FIXTURES / "cv_text.pdf"
IMAGE_PDF = FIXTURES / "cv_image.pdf"

JOB_TEXT = (
    "Vaga: Desenvolvedor Backend Python\n"
    "- 5+ anos com Python e Django\n"
    "- Experiência com AWS e Kubernetes\n"
    "Modalidade: remoto\n"
)


def _encrypted_pdf(source: Path) -> bytes:
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.append(str(source))
    writer.encrypt("senha-de-teste")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class ExtractPdfTests(unittest.TestCase):
    def test_pdf_textual_extra_em_ordem_de_leitura(self) -> None:
        doc = extract_pdf(VALID_PDF)
        self.assertEqual(doc.source_type, "pdf")
        self.assertGreater(len(doc.raw_text.strip()), 500)
        self.assertEqual(doc.metadata["page_count"], 2)
        self.assertEqual(doc.metadata["char_count"], len(doc.raw_text.strip()))
        self.assertEqual(doc.normalized_text, normalize_text(doc.raw_text))
        self.assertEqual(doc.alerts, [])

    def test_pdf_em_imagem_gera_alerta_critico(self) -> None:
        doc = extract_pdf(IMAGE_PDF)
        self.assertEqual(doc.source_type, "pdf")
        self.assertEqual(doc.metadata["page_count"], 1)
        self.assertLess(len(doc.raw_text.strip()), 100)
        self.assertEqual(
            doc.alerts,
            ["PDF baseado em imagem ou texto insuficiente (< 100 caracteres)"],
        )

    def test_pdf_ausente(self) -> None:
        with self.assertRaises(FileNotFoundAppError):
            extract_pdf(FIXTURES / "nao_existe.pdf")

    def test_pdf_vazio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "vazio.pdf"
            empty.write_bytes(b"")
            with self.assertRaises(EmptyFileError):
                extract_pdf(empty)

    def test_extensao_nao_suportada(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            txt = Path(tmp) / "curriculo.txt"
            txt.write_text("texto", encoding="utf-8")
            with self.assertRaises(UnsupportedFormatError):
                extract_pdf(txt)

    def test_pdf_corrompido(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "corrompido.pdf"
            bad.write_bytes(b"%PDF-1.4\n isso nao e um PDF valido\n")
            with self.assertRaises(InvalidFileError):
                extract_pdf(bad)

    def test_pdf_criptografado(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cifrado = Path(tmp) / "protegido.pdf"
            cifrado.write_bytes(_encrypted_pdf(VALID_PDF))
            with self.assertRaises(EncryptedPDFError):
                extract_pdf(cifrado)


class CliPdfAlertTests(unittest.TestCase):
    def _run_cli(self, resume: Path, out: Path) -> tuple[int, str, str]:
        job = out.with_suffix(".job.md")
        job.write_text(JOB_TEXT, encoding="utf-8")
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = cli.main(
                [
                    "--resume",
                    str(resume),
                    "--job",
                    str(job),
                    "--out",
                    str(out),
                ]
            )
        return code, stdout.getvalue(), stderr.getvalue()

    def test_cli_image_pdf_gera_relatorio_com_alerta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "relatorio.md"
            code, stdout, stderr = self._run_cli(IMAGE_PDF, out)
            self.assertEqual(code, 0, stderr)
            self.assertIn("Alertas:", stdout)
            self.assertIn("PDF baseado em imagem ou texto insuficiente", stdout)
            report = out.read_text(encoding="utf-8")
            self.assertIn("PDF baseado em imagem ou texto insuficiente", report)

    def test_cli_pdf_textual_nao_gera_alerta_de_imagem(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "relatorio.md"
            code, stdout, stderr = self._run_cli(VALID_PDF, out)
            self.assertEqual(code, 0, stderr)
            self.assertNotIn("PDF baseado em imagem", stdout)
            self.assertNotIn("PDF baseado em imagem", out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

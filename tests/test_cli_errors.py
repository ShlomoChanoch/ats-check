"""Testes de contrato da CLI para erros de entrada (US-1.3 / F1.3).

Verifica os cenários do gherkin de US-1.3 de ponta a ponta, por linha de
comando: mensagem em stderr, ausência de traceback e código de saída
distinto para erro de entrada (2) vs. erro interno (1).

Roda com a biblioteca padrão:
    python3 -m unittest tests.test_cli_errors -v
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import cli
from src.exceptions import FileNotFoundAppError

FIXTURES = Path(__file__).resolve().parent / "fixtures"
VALID_PDF = FIXTURES / "cv_text.pdf"

try:
    from pypdf import PdfWriter

    HAS_PYPDF = True
except ImportError:  # pragma: no cover
    HAS_PYPDF = False


CV_TEXT = (
    "Currículo — Teste da Abertura\n"
    "Desenvolvedor Backend Sênior | Python, Django, AWS\n"
    "\n"
    "Resumo profissional\n"
    "Desenvolvedor de software com 8 anos de experiência em aplicações\n"
    "Python e Django, APIs REST e automação de pipelines de CI/CD.\n"
    "\n"
    "Experiência profissional\n"
    "Senior Backend Engineer — Northwind Technologies (2021–2026)\n"
    "Desenvolvimento de microsserviços em Python/Django.\n"
    "\n"
    "Formação acadêmica\n"
    "Bacharelado em Sistemas de Informação — Universidade Federal (2015–2019)\n"
    "\n"
    "Habilidades técnicas\n"
    "Python, Django, PostgreSQL, Redis, AWS, Docker, Kubernetes, Git e Linux.\n"
)

JOB_TEXT = (
    "# Vaga de Backend Sênior (Remoto)\n"
    "\n"
    "Requisitos:\n"
    "- 5+ anos com Python e Django\n"
    "- Experiência com AWS e Kubernetes\n"
    "- Boa domínio de SQL e testes automatizados\n"
    "\n"
    "Modalidade: remoto\n"
    "Região: São Paulo, Brasil\n"
)


def _encrypted_pdf(source: Path) -> bytes:
    writer = PdfWriter()
    writer.append(str(source))
    writer.encrypt("senha-de-teste")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class CliTestCase(unittest.TestCase):
    """Base: executa a CLI in-process e captura stdout/stderr/código."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def run_cli(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        code: int | None = None
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(args))
            except SystemExit as exc:  # argparse: uso inválido
                code = exc.code
        assert code is not None
        return code, out.getvalue(), err.getvalue()

    def write(self, name: str, content: str | bytes) -> Path:
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            path.write_bytes(content.encode("utf-8"))
        else:
            path.write_bytes(content)
        return path

    def assertCleanError(
        self,
        code: int,
        out: str,
        err: str,
        expected_fragment: str,
    ) -> None:
        """Contrato de erro: exit 2, stderr com mensagem, sem traceback/ruído."""
        self.assertEqual(code, 2)
        self.assertEqual(out, "", "erro de entrada não deve escrever em stdout")
        self.assertIn("Erro:", err)
        self.assertIn(expected_fragment, err)
        self.assertNotIn("Traceback", err)
        self.assertNotIn("site-packages", err)
        self.assertNotIn('File "/', err)


class MissingArgumentsTests(CliTestCase):
    def test_missing_resume_is_usage_error(self) -> None:
        code, out, err = self.run_cli("--job", "vaga.txt")
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("--resume", err)
        self.assertIn("required", err)
        self.assertNotIn("Traceback", err)

    def test_missing_job_is_usage_error(self) -> None:
        code, out, err = self.run_cli("--resume", "cv.pdf")
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("--job", err)
        self.assertNotIn("Traceback", err)

    def test_invalid_lang_is_rejected(self) -> None:
        code, out, err = self.run_cli(
            "--resume", "cv.pdf", "--job", "vaga.txt", "--lang", "es"
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("invalid choice", err)
        self.assertIn("--lang", err)
        self.assertNotIn("Traceback", err)


class MissingFileTests(CliTestCase):
    def test_resume_not_found(self) -> None:
        missing = self.dir / "inexistente.pdf"
        code, out, err = self.run_cli(
            "--resume", str(missing), "--job", str(self.write("vaga.txt", JOB_TEXT))
        )
        self.assertCleanError(
            code, out, err, f"arquivo de currículo não encontrado em {missing}"
        )

    def test_job_not_found(self) -> None:
        missing = self.dir / "inexistente.txt"
        code, out, err = self.run_cli("--resume", str(VALID_PDF), "--job", str(missing))
        self.assertCleanError(
            code, out, err, f"arquivo de vaga não encontrado em {missing}"
        )

    def test_empty_resume_file(self) -> None:
        vazio = self.write("vazio.pdf", b"")
        code, out, err = self.run_cli(
            "--resume", str(vazio), "--job", str(self.write("vaga.txt", JOB_TEXT))
        )
        self.assertCleanError(code, out, err, "vazio (0 bytes)")

    def test_empty_job_file(self) -> None:
        vazio = self.write("vaga.txt", "")
        code, out, err = self.run_cli("--resume", str(VALID_PDF), "--job", str(vazio))
        self.assertCleanError(code, out, err, "vazio")

    def test_unsupported_extension_resume(self) -> None:
        png = self.write("curriculo.png", b"\x89PNG\r\n\x1a\n" + b"0" * 64)
        code, out, err = self.run_cli(
            "--resume", str(png), "--job", str(self.write("vaga.txt", JOB_TEXT))
        )
        self.assertCleanError(code, out, err, 'extensão não suportada ".png"')

    def test_directory_as_resume(self) -> None:
        code, out, err = self.run_cli(
            "--resume", str(self.dir), "--job", str(self.write("vaga.txt", JOB_TEXT))
        )
        self.assertCleanError(code, out, err, "diretório")


class CorruptedFilesTests(CliTestCase):
    def test_corrupt_pdf_has_clean_error_without_library_noise(self) -> None:
        """PDF com cauda íntegra e objetos quebrados: erro limpo, sem avisos
        de diagnóstico da pypdf antes da mensagem."""
        quebrado = self.write(
            "quebrado.pdf",
            b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n"
            b"trailer\n<< /Root 999 0 R >>\n%%EOF\nstartxref\n0\n%%EOF\n",
        )
        code, out, err = self.run_cli(
            "--resume", str(quebrado), "--job", str(self.write("vaga.txt", JOB_TEXT))
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertTrue(err.startswith("Erro:"), err[:200])
        self.assertNotIn("Traceback", err)
        # Ruído de biblioteca não deve aparecer antes/mensagem do erro.
        for noise in ("startxref", 'Cannot find "/Root"', "parsing for Object Streams"):
            self.assertNotIn(noise, err)

    def test_truncated_pdf_is_rejected(self) -> None:
        if not VALID_PDF.exists():
            self.skipTest("fixture de PDF textual ausente")
        truncado = self.write("truncado.pdf", VALID_PDF.read_bytes()[:-64])
        code, out, err = self.run_cli(
            "--resume", str(truncado), "--job", str(self.write("vaga.txt", JOB_TEXT))
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("Erro:", err)
        self.assertNotIn("Traceback", err)

    @unittest.skipUnless(HAS_PYPDF, "pypdf não instalado")
    def test_encrypted_pdf_is_rejected(self) -> None:
        if not VALID_PDF.exists():
            self.skipTest("fixture de PDF textual ausente")
        cifrado = self.write("protegido.pdf", _encrypted_pdf(VALID_PDF))
        code, out, err = self.run_cli(
            "--resume", str(cifrado), "--job", str(self.write("vaga.txt", JOB_TEXT))
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("criptografado", err)
        self.assertNotIn("Traceback", err)

    def test_image_pdf_is_handled_cleanly(self) -> None:
        """PDF em imagem é tratamento limpo, nunca traceback.

        O contrato de US-1.3 é ausência de crash e mensagem acionável. O
        destino específico (erro com exit 2 hoje via adaptador de extração da
        CLI, ou alerta crítico no relatório com exit 0 quando US-2.1 estiver
        implementado) é definido por F2.1/regra check_text_yield; aqui ficamos
        no invariante de US-1.3.
        """
        image_pdf = FIXTURES / "cv_image.pdf"
        if not image_pdf.exists():
            self.skipTest("fixture de PDF imagem ausente")
        code, out, err = self.run_cli(
            "--resume", str(image_pdf), "--job", str(self.write("vaga.txt", JOB_TEXT))
        )

        self.assertNotIn("Traceback", out + err)
        if code == 2:
            self.assertEqual(out, "")
            self.assertTrue(err.startswith("Erro:"), err[:200])
            self.assertIn("Erro:", err)
        else:
            self.assertEqual(code, 0)
            self.assertIn("alerta", (out + err).lower())

    def test_corrupt_docx_is_rejected(self) -> None:
        corrompido = self.write("corrompido.docx", b"isto nao e um zip docx")
        code, out, err = self.run_cli(
            "--resume", str(corrompido), "--job", str(self.write("vaga.txt", JOB_TEXT))
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("Erro:", err)
        self.assertNotIn("Traceback", err)


class ConfigErrorTests(CliTestCase):
    def _weights(self, content: str, name: str = "weights.yaml") -> Path:
        return self.write(name, content)

    def test_missing_weights_file(self) -> None:
        code, out, err = self.run_cli(
            "--resume",
            str(VALID_PDF),
            "--job",
            str(self.write("vaga.txt", JOB_TEXT)),
            "--weights",
            str(self.dir / "nao-existe.yaml"),
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("configuração não encontrado", err)
        self.assertNotIn("Traceback", err)

    def test_negative_weight_is_rejected(self) -> None:
        weights = self._weights(
            "criteria:\n"
            "  stack: -10\n"
            "  cargo: 50\n"
            "  nivel: 20\n"
            "  modalidade: 10\n"
            "  localizacao: 10\n"
            "  salario: 5\n"
            "technologies: {}\n"
        )
        code, out, err = self.run_cli(
            "--resume",
            str(VALID_PDF),
            "--job",
            str(self.write("vaga.txt", JOB_TEXT)),
            "--weights",
            str(weights),
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("não pode ser negativo", err)
        self.assertNotIn("Traceback", err)

    def test_zero_sum_weights_are_rejected(self) -> None:
        weights = self._weights(
            "criteria:\n"
            "  stack: 0\n"
            "  cargo: 0\n"
            "  nivel: 0\n"
            "  modalidade: 0\n"
            "  localizacao: 0\n"
            "  salario: 0\n"
            "technologies: {}\n"
        )
        code, out, err = self.run_cli(
            "--resume",
            str(VALID_PDF),
            "--job",
            str(self.write("vaga.txt", JOB_TEXT)),
            "--weights",
            str(weights),
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("soma dos pesos é zero", err)

    def test_technology_weight_above_five_is_rejected(self) -> None:
        weights = self._weights(
            "criteria:\n"
            "  stack: 30\n"
            "  cargo: 25\n"
            "  nivel: 20\n"
            "  modalidade: 10\n"
            "  localizacao: 10\n"
            "  salario: 5\n"
            "technologies:\n"
            "  Python: 6\n"
        )
        code, out, err = self.run_cli(
            "--resume",
            str(VALID_PDF),
            "--job",
            str(self.write("vaga.txt", JOB_TEXT)),
            "--weights",
            str(weights),
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("fora do intervalo inteiro 0..5", err)

    def test_broken_yaml_is_rejected_with_key_context(self) -> None:
        weights = self._weights("criteria: [a, b\n")
        code, out, err = self.run_cli(
            "--resume",
            str(VALID_PDF),
            "--job",
            str(self.write("vaga.txt", JOB_TEXT)),
            "--weights",
            str(weights),
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("erro de sintaxe YAML", err)
        self.assertNotIn("Traceback", err)

    def test_invalid_weights_extension_is_rejected(self) -> None:
        weights = self.write("weights.json", "{}\n")
        code, out, err = self.run_cli(
            "--resume",
            str(VALID_PDF),
            "--job",
            str(self.write("vaga.txt", JOB_TEXT)),
            "--weights",
            str(weights),
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn(".yaml ou .yml", err)

    def test_invalid_parsers_file_is_rejected(self) -> None:
        code, out, err = self.run_cli(
            "--resume",
            str(VALID_PDF),
            "--job",
            str(self.write("vaga.txt", JOB_TEXT)),
            "--parsers",
            "/etc/passwd",
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("Erro:", err)
        self.assertNotIn("Traceback", err)


class InternalErrorTests(CliTestCase):
    """Erro interno: exit 1, mensagem genérica, traceback oculto por padrão."""

    def test_internal_error_exit_1_without_traceback(self) -> None:
        with mock.patch.object(cli, "run", side_effect=RuntimeError("boom interno")):
            code, out, err = self.run_cli(
                "--resume",
                str(VALID_PDF),
                "--job",
                str(self.write("vaga.txt", JOB_TEXT)),
            )
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("Erro interno:", err)
        self.assertIn("RuntimeError", err)
        self.assertNotIn("Traceback", err)
        self.assertIn("--debug", err)

    def test_internal_error_with_debug_shows_traceback(self) -> None:
        with mock.patch.object(cli, "run", side_effect=RuntimeError("boom interno")):
            code, _out, err = self.run_cli(
                "--resume",
                str(VALID_PDF),
                "--job",
                str(self.write("vaga.txt", JOB_TEXT)),
                "--debug",
            )
        self.assertEqual(code, 1)
        self.assertIn("Traceback", err)
        self.assertIn("boom interno", err)


class SuccessTests(CliTestCase):
    def test_success_exit_0_writes_report_and_prints_checklist(self) -> None:
        cv = self.write("cv.txt", CV_TEXT)
        job = self.write("vaga.txt", JOB_TEXT)
        out_path = self.dir / "out" / "relatorio.md"

        code, stdout, stderr = self.run_cli(
            "--resume", str(cv), "--job", str(job), "--out", str(out_path)
        )

        self.assertEqual(code, 0, stderr)
        self.assertIn("Checklist de legibilidade", stdout)
        self.assertIn("Nota de legibilidade", stdout)
        self.assertTrue(out_path.exists(), "relatório não foi gravado")
        self.assertGreater(out_path.stat().st_size, 0)
        self.assertNotIn("Traceback", stderr)

    def test_success_with_pdf_and_job_md(self) -> None:
        if not VALID_PDF.exists():
            self.skipTest("fixture de PDF textual ausente")
        job = self.write("vaga.md", JOB_TEXT)
        out_path = self.dir / "relatorio.md"

        code, stdout, stderr = self.run_cli(
            "--resume", str(VALID_PDF), "--job", str(job), "--out", str(out_path)
        )

        self.assertEqual(code, 0, stderr)
        self.assertIn("Checklist de legibilidade", stdout)
        self.assertTrue(out_path.exists())
        self.assertNotIn("Traceback", stderr)

    def test_validation_blocks_rules_and_matcher(self) -> None:
        """Nenhuma regra ou matching roda com entrada inválida."""
        job = self.write("vaga.txt", JOB_TEXT)
        with (
            mock.patch.object(
                cli,
                "validate_inputs",
                side_effect=FileNotFoundAppError(
                    "arquivo de currículo não encontrado em inválido.pdf"
                ),
            ),
            mock.patch(
                "src.rules_engine.evaluate_ats_rules",
                side_effect=AssertionError("rules_engine não deveria ser chamado"),
            ),
            mock.patch(
                "src.matcher.compute_match_score",
                side_effect=AssertionError("matcher não deveria ser chamado"),
            ),
        ):
            code, out, err = self.run_cli("--resume", "invalido.pdf", "--job", str(job))
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("não encontrado", err)
        self.assertNotIn("Traceback", err)

    def test_whitespace_only_job_is_rejected(self) -> None:
        vaga = self.write("vaga.txt", "   \n\t\n  ")
        code, out, err = self.run_cli("--resume", str(VALID_PDF), "--job", str(vaga))
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("Erro:", err)
        self.assertNotIn("Traceback", err)

    def test_error_does_not_write_report(self) -> None:
        out_path = self.dir / "nao_deve_existir.md"
        code, _, _ = self.run_cli(
            "--resume",
            str(self.dir / "inexistente.pdf"),
            "--job",
            str(self.write("vaga.txt", JOB_TEXT)),
            "--out",
            str(out_path),
        )
        self.assertEqual(code, 2)
        self.assertFalse(out_path.exists())

    def test_dump_raw_is_not_printed_on_error(self) -> None:
        code, stdout, _ = self.run_cli(
            "--resume",
            str(self.dir / "inexistente.pdf"),
            "--job",
            str(self.write("vaga.txt", JOB_TEXT)),
            "--dump-raw",
        )
        self.assertEqual(code, 2)
        self.assertNotIn("INÍCIO DO TEXTO CRU", stdout)
        self.assertNotIn("===== INÍCIO", stdout)


if __name__ == "__main__":
    unittest.main()

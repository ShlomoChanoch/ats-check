"""Testes de validação de entradas e tratamento de erros (US-1.3 / F1.3).

Foco na camada ``src.validation``, que roda antes de qualquer processamento
(parser -> rules_engine -> matcher): cada falha sobe como uma exceção de
domínio específica, com mensagem humanizada em português e código de saída
próprio, e nunca chega ao motor de regras com arquivo inválido.

Roda com a biblioteca padrão:
    python3 -m unittest tests.test_validation -v
"""

from __future__ import annotations

import io
import logging
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import validation
from src.exceptions import (
    EmptyFileError,
    EncryptedPDFError,
    FileNotFoundAppError,
    InvalidConfigError,
    InvalidFileError,
    PermissionDeniedError,
    UnsupportedFormatError,
)
from src.validation import (
    SUPPORTED_EXTENSIONS,
    validate_input_file,
    validate_inputs,
    validate_weights_path,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
VALID_PDF = FIXTURES / "cv_text.pdf"

try:  # pypdf é opcional no projeto (usado por validação e extração de PDF)
    from pypdf import PdfWriter

    HAS_PYPDF = True
except ImportError:  # pragma: no cover
    HAS_PYPDF = False


def _encrypted_pdf(source: Path) -> bytes:
    """Retorna um PDF com a mesma página, protegido por senha."""
    writer = PdfWriter()
    writer.append(str(source))
    writer.encrypt("senha-de-teste")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class _FixtureCase(unittest.TestCase):
    """Cria arquivos em um diretório temporário e limpa ao final."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write(self, name: str, content: str | bytes) -> Path:
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            path.write_bytes(content.encode("utf-8"))
        else:
            path.write_bytes(content)
        return path


class ValidateInputFileTests(_FixtureCase):
    """Cobertura dos contratos de validação por tipo de falha."""

    def test_pdf_valido_e_aceito(self) -> None:
        if not VALID_PDF.exists():
            self.skipTest("fixture de PDF textual ausente: tests/fixtures/cv_text.pdf")
        self.assertEqual(validate_input_file(VALID_PDF, role="currículo"), VALID_PDF)

    def test_extensoes_suportadas_sao_as_documentadas(self) -> None:
        self.assertEqual(SUPPORTED_EXTENSIONS, (".pdf", ".docx", ".txt", ".md"))

    def test_extensao_maiuscula_aceita(self) -> None:
        if not VALID_PDF.exists():
            self.skipTest("fixture de PDF textual ausente")
        upper = self.write("CV.PDF", VALID_PDF.read_bytes())
        self.assertEqual(validate_input_file(upper, role="currículo"), upper)

    def test_arquivo_inexistente_levanta_file_not_found(self) -> None:
        missing = self.dir / "nao-existe.pdf"
        with self.assertRaises(FileNotFoundAppError) as ctx:
            validate_input_file(missing, role="currículo")
        exc = ctx.exception
        self.assertEqual(exc.code, "file_not_found")
        self.assertEqual(exc.exit_code, 2)
        self.assertIn("não encontrado", exc.message)
        self.assertIn(str(missing), exc.message)

    def test_caminho_inexistente_da_vaga_usa_role_vaga(self) -> None:
        with self.assertRaises(FileNotFoundAppError) as ctx:
            validate_input_file(self.dir / "nao-existe.md", role="vaga")
        self.assertIn("vaga", ctx.exception.message)

    def test_diretorio_rejeitado(self) -> None:
        with self.assertRaises(InvalidFileError) as ctx:
            validate_input_file(self.dir, role="currículo")
        self.assertIn("diretório", ctx.exception.message)

    def test_fifo_nao_arquivo_regular_rejeitado(self) -> None:
        # Em ambientes sem suporte a FIFO (alguns containers), o teste é pulado.
        fifo_path = self.dir / "pipe.pdf"
        try:
            os.mkfifo(fifo_path)
        except (AttributeError, OSError):
            self.skipTest("sistema de arquivos não suporta FIFO")
        with self.assertRaises(InvalidFileError) as ctx:
            validate_input_file(fifo_path, role="currículo")
        self.assertIn("não é um arquivo regular", ctx.exception.message)

    def test_extensao_nao_suportada_png(self) -> None:
        png = self.write("curriculo.png", b"\x89PNG\r\n\x1a\n" + b"0" * 64)
        with self.assertRaises(UnsupportedFormatError) as ctx:
            validate_input_file(png, role="currículo")
        exc = ctx.exception
        self.assertEqual(exc.code, "unsupported_format")
        self.assertEqual(exc.exit_code, 2)
        self.assertIn(".png", exc.message)
        self.assertIn(".pdf", exc.message)  # lista os formatos aceitos

    def test_arquivo_sem_extensao_rejeitado(self) -> None:
        sem_ext = self.write("curriculo", b"texto")
        with self.assertRaises(UnsupportedFormatError) as ctx:
            validate_input_file(sem_ext, role="currículo")
        self.assertIn("sem extensão", ctx.exception.message)

    def test_pdf_zero_bytes_levanta_empty_file(self) -> None:
        vazio = self.write("vazio.pdf", b"")
        with self.assertRaises(EmptyFileError) as ctx:
            validate_input_file(vazio, role="currículo")
        self.assertEqual(ctx.exception.code, "empty_file")
        self.assertEqual(ctx.exception.exit_code, 2)
        self.assertIn("0 bytes", ctx.exception.message)

    def test_txt_ou_md_so_com_espacos_e_vazio(self) -> None:
        for name in ("so-espacos.txt", "so-espacos.md"):
            path = self.write(name, "   \n\t\n  \n")
            with self.assertRaises(EmptyFileError) as ctx:
                validate_input_file(path, role="currículo")
            self.assertIn("só contém espaços", ctx.exception.message)

    def test_docx_zero_bytes_levanta_empty_file(self) -> None:
        vazio = self.write("vazio.docx", b"")
        with self.assertRaises(EmptyFileError):
            validate_input_file(vazio, role="currículo")

    def test_texto_binario_com_null_rejeitado(self) -> None:
        binario = self.write("curriculo.txt", b"Python\x00Django\x00")
        with self.assertRaises(InvalidFileError) as ctx:
            validate_input_file(binario, role="currículo")
        self.assertIn("binário", ctx.exception.message)

    def test_pdf_com_header_invalido_rejeitado(self) -> None:
        # Texto puro renomeado para .pdf: sem assinatura %PDF-.
        falso = self.write("falso.pdf", b"isto apenas e texto, nao e um pdf\n")
        with self.assertRaises(InvalidFileError) as ctx:
            validate_input_file(falso, role="currículo")
        self.assertIn("corrompido", ctx.exception.message)
        self.assertIn("%PDF-", ctx.exception.message)

    def test_pdf_sem_marcador_final_rejeitado(self) -> None:
        # Cabeçalho válido mas truncado: sem %%EOF/startxref.
        truncado = self.write("truncado.pdf", b"%PDF-1.7\n1 0 obj\n<<>>\n")
        with self.assertRaises(InvalidFileError) as ctx:
            validate_input_file(truncado, role="currículo")
        self.assertIn("truncado", ctx.exception.message)

    def test_pdf_com_cauda_intacta_passa_na_validacao_estrutural(self) -> None:
        """A validação é estrutural, não semântica.

        Um PDF com cabeçalho e cauda íntegros, mas com objetos quebrados,
        passa pela validação (que não lê conteúdo) e é rejeitado depois, na
        extração, com mensagem limpa. Isso garante que a validação não
        prometa mais do que pode garantir.
        """
        quebrado = (
            b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n"
            b"trailer\n<< /Root 999 0 R >>\n%%EOF\nstartxref\n0\n%%EOF\n"
        )
        path = self.write("quebrado.pdf", quebrado)
        self.assertEqual(validate_input_file(path, role="currículo"), path)

    @unittest.skipUnless(HAS_PYPDF, "pypdf não instalado")
    def test_pdf_cifrado_levanta_encrypted_pdf(self) -> None:
        if not VALID_PDF.exists():
            self.skipTest("fixture de PDF textual ausente")
        cifrado = self.write("protegido.pdf", _encrypted_pdf(VALID_PDF))
        with self.assertRaises(EncryptedPDFError) as ctx:
            validate_input_file(cifrado, role="currículo")
        exc = ctx.exception
        self.assertEqual(exc.code, "encrypted_pdf")
        self.assertEqual(exc.exit_code, 2)
        self.assertIn("criptografado", exc.message)
        self.assertIn(str(cifrado), exc.message)

    @unittest.skipUnless(HAS_PYPDF, "pypdf não instalado")
    def test_pdf_cifrado_detectado_sem_pypdf(self) -> None:
        """O fallback por bytes também reconhece /Encrypt (sem pypdf)."""
        if not VALID_PDF.exists():
            self.skipTest("fixture de PDF textual ausente")
        cifrado = self.write("protegido.pdf", _encrypted_pdf(VALID_PDF))

        with (
            unittest.mock.patch.object(
                validation, "_open_pdf_reader", return_value=None
            ),
            self.assertRaises(EncryptedPDFError),
        ):
            validate_input_file(cifrado, role="currículo")

    def test_docx_corrompido_nao_e_zip(self) -> None:
        corrompido = self.write("corrompido.docx", b"isto nao e um zip docx")
        with self.assertRaises(InvalidFileError) as ctx:
            validate_input_file(corrompido, role="currículo")
        self.assertIn(".docx", ctx.exception.message)

    def test_docx_zip_sem_word_document_xml_rejeitado(self) -> None:
        sem_conteudo = self.dir / "docx_vazio.docx"
        with zipfile.ZipFile(sem_conteudo, "w") as archive:
            archive.writestr("[Content_Types].xml", "<Types/>")
        with self.assertRaises(InvalidFileError) as ctx:
            validate_input_file(sem_conteudo, role="currículo")
        self.assertIn("word/document.xml", ctx.exception.message)

    def test_docx_valido_e_aceito(self) -> None:
        from docx import Document

        caminho = self.dir / "curriculo.docx"
        document = Document()
        document.add_paragraph("Resumo")
        document.add_paragraph("Experiência em Python")
        document.save(caminho)

        self.assertEqual(validate_input_file(caminho, role="currículo"), caminho)

    @unittest.skipIf(os.geteuid() == 0, "root ignora permissões de leitura")
    def test_arquivo_sem_permissao_de_leitura(self) -> None:
        caminho = self.write("restrito.pdf", VALID_PDF.read_bytes())
        os.chmod(caminho, 0o000)
        self.addCleanup(os.chmod, caminho, 0o644)
        with self.assertRaises(PermissionDeniedError) as ctx:
            validate_input_file(caminho, role="currículo")
        self.assertEqual(ctx.exception.code, "permission_denied")
        self.assertEqual(ctx.exception.exit_code, 2)
        self.assertIn("sem permissão de leitura", ctx.exception.message)

    def test_validate_inputs_valida_resume_primeiro(self) -> None:
        """Com dois problemas, o erro do --resume é o reportado (ordem CLI)."""
        with self.assertRaises(FileNotFoundAppError) as ctx:
            validate_inputs(
                str(self.dir / "nao-existe-cv.pdf"),
                str(self.dir / "nao-existe-vaga.txt"),
            )
        self.assertIn("currículo", ctx.exception.message)

    def test_validate_inputs_retorna_paths(self) -> None:
        if not VALID_PDF.exists():
            self.skipTest("fixture de PDF textual ausente")
        job = self.write("vaga.txt", "Vaga de teste\nRequisitos: Python\n")
        resume, job_path = validate_inputs(str(VALID_PDF), str(job))
        self.assertEqual(resume, VALID_PDF)
        self.assertEqual(job_path, job)

    def test_validate_inputs_com_txt_com_acentos(self) -> None:
        """A vaga em .txt com acentuação é aceita e o caminho volta intacto."""
        if not VALID_PDF.exists():
            self.skipTest("fixture de PDF textual ausente")
        job = self.write("vaga.txt", "Vaga em português: órgão, coração")
        _, job_path = validate_inputs(str(VALID_PDF), str(job))
        self.assertEqual(job_path, job)


class ValidateWeightsPathTests(_FixtureCase):
    """Validação do arquivo --weights (acesso/formato; schema é US-1.2)."""

    def test_weights_valido(self) -> None:
        caminho = self.write("weights.yaml", "criteria: {}\n")
        self.assertEqual(validate_weights_path(str(caminho)), caminho)

    def test_weights_inexistente(self) -> None:
        with self.assertRaises(InvalidConfigError) as ctx:
            validate_weights_path(str(self.dir / "nao-existe.yaml"))
        self.assertEqual(ctx.exception.code, "invalid_config")
        self.assertIn("não encontrado", ctx.exception.message)

    def test_weights_diretorio(self) -> None:
        with self.assertRaises(InvalidConfigError) as ctx:
            validate_weights_path(str(self.dir))
        self.assertIn("diretório", ctx.exception.message)

    def test_weights_extensao_invalida(self) -> None:
        caminho = self.write("weights.json", "{}\n")
        with self.assertRaises(InvalidConfigError) as ctx:
            validate_weights_path(str(caminho))
        self.assertIn(".yaml ou .yml", ctx.exception.message)

    def test_weights_zero_bytes(self) -> None:
        caminho = self.write("vazio.yaml", b"")
        with self.assertRaises(InvalidConfigError) as ctx:
            validate_weights_path(str(caminho))
        self.assertIn("vazio", ctx.exception.message)


class QuietParserLogsTests(unittest.TestCase):
    """O silencio de logs da biblioteca não vaza para fora do bloco."""

    def test_restaura_niveis_anteriores(self) -> None:
        raiz = logging.getLogger("pypdf")
        original = raiz.level
        raiz.setLevel(logging.WARNING)
        try:
            with validation.quiet_parser_logs():
                self.assertEqual(raiz.level, logging.ERROR)
                # Herdeiros (ex.: pypdf._reader) herdam o nível silenciado.
                self.assertEqual(
                    logging.getLogger("pypdf._reader").getEffectiveLevel(),
                    logging.ERROR,
                )
            # Restaurado ao nível que existia antes do bloco (WARNING aqui).
            self.assertEqual(raiz.level, logging.WARNING)
        finally:
            raiz.setLevel(original)

    def test_nao_altera_loggers_irrelacionados(self) -> None:
        outro = logging.getLogger("src.rules_engine")
        anterior = outro.level
        try:
            with validation.quiet_parser_logs():
                self.assertEqual(outro.level, anterior)
            self.assertEqual(outro.level, anterior)
        finally:
            outro.setLevel(anterior)


if __name__ == "__main__":
    unittest.main()

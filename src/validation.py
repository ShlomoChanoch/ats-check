"""Validação de arquivos de entrada antes de acionar o pipeline (US-1.3 / F1.3).

Regra de ouro: nada é processado (``parser`` -> ``rules_engine`` -> ``matcher``)
antes de esta camada terminar com sucesso. Ela cobre:

* existência e tipo do arquivo (arquivo regular, não diretório/fifo);
* permissão de leitura efetiva (tentativa real de abertura);
* extensão suportada (``.pdf``, ``.docx``, ``.txt``, ``.md``);
* tamanho maior que zero;
* integridade/segurança do conteúdo: cabeçalho e marcador final de PDF,
  detecção de PDF criptografado, estrutura ZIP de ``.docx`` e rejeição de
  binário disfarçado de texto.

Toda falha sobe como uma :class:`src.exceptions.AppError` com mensagem
humanizada em português; a CLI (F1.3) formata a saída e escolhe o código de
saída. Nenhum stack trace é exibido ao usuário.
"""

from __future__ import annotations

import contextlib
import logging
import os
import zipfile
from collections.abc import Iterator
from pathlib import Path

from src.exceptions import (
    EmptyFileError,
    EncryptedPDFError,
    FileNotFoundAppError,
    InvalidConfigError,
    InvalidFileError,
    PermissionDeniedError,
    UnsupportedFormatError,
)

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "quiet_parser_logs",
    "validate_input_file",
    "validate_inputs",
    "validate_weights_path",
]

# Extensões aceitas para currículo e vaga (F1.3). A comparação é case-insensitive.
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".txt", ".md")
TEXT_EXTENSIONS: tuple[str, ...] = (".txt", ".md")
CONFIG_EXTENSIONS: tuple[str, ...] = (".yaml", ".yml")

_PDF_MAGIC = b"%PDF-"
_DOCX_MAGIC = b"PK\x03\x04"
_HEAD_BYTES = 1024
_TAIL_BYTES = 64 * 1024
_MAX_TEXT_SCAN = 8 * 1024 * 1024
_BINARY_SCAN_BYTES = 8192

# Raízes de logger de bibliotecas que leem PDF. Elas emitem avisos de
# diagnóstico (pypdf/pdfminer) para PDFs com estrutura questionável antes de
# qualquer erro; no CLI isso viraria ruído técnico antes da nossa mensagem.
_LIB_LOG_ROOTS: tuple[str, ...] = ("pypdf", "pdfminer", "pdfplumber")


@contextlib.contextmanager
def quiet_parser_logs(level: int = logging.ERROR) -> Iterator[None]:
    """Silencia o diagnóstico de bibliotecas de leitura de PDF.

    PDFs corrompidos ou não conformes fazem ``pypdf``/``pdfminer`` chamarem
    ``logger_warning`` na saída de erro do terminal. Isso aparece antes da
    mensagem humanizada e confunde o usuário, que precisa ver apenas o erro
    acionável. O contexto restaura os níveis anteriores ao sair, de modo que a
    mudança não vaza para o resto do processo (nem para bibliotecas que uso
    ``logging`` esperando ver os avisos).
    """
    targets = [logging.getLogger(name) for name in _LIB_LOG_ROOTS]
    previous = [(logger, logger.level) for logger in targets]
    for logger in targets:
        logger.setLevel(level)
    try:
        yield
    finally:
        for logger, prev in previous:
            logger.setLevel(prev)


def validate_input_file(path: object, role: str = "currículo") -> Path:
    """Valida um arquivo de entrada e devolve o :class:`~pathlib.Path`.

    Args:
        path: Caminho informado pelo usuário (string ou ``Path``).
        role: Nome amigável usado nas mensagens (``"currículo"`` ou ``"vaga"``).

    Raises:
        FileNotFoundAppError: O caminho não existe.
        UnsupportedFormatError: A extensão não está em :data:`SUPPORTED_EXTENSIONS`.
        EmptyFileError: O arquivo tem 0 bytes.
        PermissionDeniedError: O arquivo não pode ser aberto para leitura.
        InvalidFileError: O caminho não é um arquivo regular ou o conteúdo não
            corresponde ao tipo declarado (PDF/DOCX truncado, corrompido ou
            binário; texto em codificação não suportada).
        EncryptedPDFError: O PDF está criptografado e não pode ser lido.

    Returns:
        O caminho validado (como ``Path``).
    """
    raw = os.fspath(path)
    candidate = Path(raw)

    if not candidate.exists():
        raise FileNotFoundAppError(f"arquivo de {role} não encontrado em {raw}")

    if candidate.is_dir():
        raise InvalidFileError(
            f"caminho de {role} é um diretório, não um arquivo: {raw}"
        )

    if not candidate.is_file():
        raise InvalidFileError(f"caminho de {role} não é um arquivo regular: {raw}")

    extension = candidate.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        if extension:
            raise UnsupportedFormatError(
                f'extensão não suportada "{extension}" para {role}; '
                f"formatos aceitos: {', '.join(SUPPORTED_EXTENSIONS)}"
            )
        raise UnsupportedFormatError(
            f"arquivo sem extensão suportada para {role}: {raw}; "
            f"formatos aceitos: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    try:
        size = candidate.stat().st_size
    except OSError as exc:  # pragma: no cover - rede/SELinux adversos
        raise InvalidFileError(
            f"não foi possível ler as informações de {raw}: {exc}"
        ) from exc

    if size == 0:
        raise EmptyFileError(f"arquivo de {role} vazio (0 bytes) em {raw}")

    # Prova real de leitura: os bit masks (os.access) enganam quando o processo
    # é root ou quando montagens negam acesso por ACL/SELinux.
    try:
        with candidate.open("rb") as handle:
            handle.read(1)
    except PermissionError as exc:
        raise PermissionDeniedError(
            f"sem permissão de leitura para o arquivo de {role} em {raw}"
        ) from exc
    except OSError as exc:
        raise InvalidFileError(f"falha ao abrir {raw} para leitura: {exc}") from exc

    if extension == ".pdf":
        _validate_pdf(candidate, raw, role)
    elif extension == ".docx":
        _validate_docx(candidate, raw, role)
    else:
        _validate_text(candidate, raw, role)

    return candidate


def validate_inputs(resume: str, job: str) -> tuple[Path, Path]:
    """Valida currículo e vaga na ordem da linha de comando.

    O currículo é validado primeiro: em caso de dois problemas, o erro do
    ``--resume`` é o reportado (ordem dos argumentos da CLI).
    """
    resume_path = validate_input_file(resume, role="currículo")
    job_path = validate_input_file(job, role="vaga")
    return resume_path, job_path


def validate_weights_path(path: str) -> Path:
    """Valida o arquivo ``--weights`` (existência, tipo, extensão e leitura).

    A schema semântica dos pesos (soma, faixas 0-5) é responsabilidade da
    camada de configuração (US-1.2); aqui checamos apenas o acesso e o formato.
    """
    candidate = Path(path)

    if not candidate.exists():
        raise InvalidConfigError(f"arquivo de configuração não encontrado em {path}")

    if candidate.is_dir():
        raise InvalidConfigError(
            f"caminho de configuração é um diretório, esperado um arquivo YAML: {path}"
        )

    if candidate.suffix.lower() not in CONFIG_EXTENSIONS:
        raise InvalidConfigError(
            f"formato de configuração não suportado em {path}; use .yaml ou .yml"
        )

    try:
        size = candidate.stat().st_size
    except OSError as exc:
        raise InvalidConfigError(
            f"não foi possível ler as configurações em {path}: {exc}"
        ) from exc

    if size == 0:
        raise InvalidConfigError(f"arquivo de configuração vazio em {path}")

    try:
        with candidate.open("rb") as handle:
            handle.read(1)
    except PermissionError as exc:
        raise InvalidConfigError(
            f"sem permissão de leitura para o arquivo de configuração em {path}"
        ) from exc
    except OSError as exc:
        raise InvalidConfigError(
            f"falha ao ler o arquivo de configuração {path}: {exc}"
        ) from exc

    return candidate


def _validate_pdf(path: Path, raw: str, role: str) -> None:
    """Integridade estrutural e criptografia de um PDF."""
    head = _read_head(path, _HEAD_BYTES)
    if _PDF_MAGIC not in head:
        raise InvalidFileError(
            f"arquivo de {role} inválido ou corrompido em {raw}; "
            "esperado um PDF com cabeçalho %PDF-"
        )

    if not _pdf_has_end_marker(path):
        raise InvalidFileError(
            f"arquivo de {role} inválido ou truncado em {raw}; "
            "PDF sem marcador final (%%EOF) ou da tabela de offsets (startxref)"
        )

    if _pdf_is_encrypted(path):
        raise EncryptedPDFError(
            f"o PDF em {raw} está criptografado/protegido por senha e não pode "
            "ser lido por parsers ATS; remova a proteção ou exporte um PDF "
            "sem senha"
        )


def _validate_docx(path: Path, raw: str, role: str) -> None:
    """Integridade de um .docx (pacote Open XML) antes de abrir com python-docx."""
    if _read_head(path, 4) != _DOCX_MAGIC:
        raise InvalidFileError(
            f"arquivo de {role} inválido em {raw}; .docx corrompido ou não é um pacote ZIP"
        )

    try:
        with zipfile.ZipFile(path) as archive:
            corrupted_entry = archive.testzip()
            if corrupted_entry is not None:
                raise InvalidFileError(
                    f"arquivo de {role} corrompido em {raw}; "
                    f"elemento ZIP inválido: {corrupted_entry}"
                )
            names = set(archive.namelist())
    except InvalidFileError:
        raise
    except PermissionError as exc:
        raise PermissionDeniedError(
            f"sem permissão de leitura para o arquivo de {role} em {raw}"
        ) from exc
    except zipfile.BadZipFile as exc:
        raise InvalidFileError(
            f"arquivo de {role} inválido em {raw}; .docx corrompido ou não é um pacote ZIP"
        ) from exc
    except OSError as exc:
        raise InvalidFileError(f"falha ao ler {raw}: {exc}") from exc

    if "word/document.xml" not in names:
        raise InvalidFileError(
            f"arquivo de {role} inválido em {raw}; .docx sem conteúdo "
            "(word/document.xml ausente)"
        )


def _validate_text(path: Path, raw: str, role: str) -> None:
    """Rejeita binário e codificações sem suporte em .txt/.md."""
    try:
        data = path.read_bytes()
    except PermissionError as exc:
        raise PermissionDeniedError(
            f"sem permissão de leitura para o arquivo de {role} em {raw}"
        ) from exc
    except OSError as exc:
        raise InvalidFileError(f"falha ao ler {raw}: {exc}") from exc

    if b"\x00" in data[:_BINARY_SCAN_BYTES]:
        raise InvalidFileError(
            f"arquivo de {role} binário ou corrompido em {raw}; esperado texto"
        )

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = data.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise InvalidFileError(
                f"arquivo de {role} com codificação não suportada em {raw}; "
                "esperado UTF-8 ou Latin-1/cp1252"
            ) from exc

    if not text.strip():
        raise EmptyFileError(f"arquivo de {role} vazio ou só contém espaços em {raw}")


def _pdf_has_end_marker(path: Path) -> bool:
    """Verifica ``%%EOF`` e ``startxref`` na cauda do arquivo (detecta truncamento)."""
    tail = _read_tail(path, _TAIL_BYTES)
    return b"%%EOF" in tail and b"startxref" in tail


def _pdf_is_encrypted(path: Path) -> bool:
    """Detecta PDF criptografado.

    Usa pypdf quando disponível (detecção precisa via ``/Encrypt`` do trailer);
    caso contrário, faz varredura best-effort nos extremos do arquivo, o que
    cobre o caso de PDF sem as dependências de extração instaladas.
    """
    reader = _open_pdf_reader(path)
    if reader is not None:
        try:
            return bool(reader.is_encrypted)
        except Exception:  # noqa: BLE001, S110 - falhou; usa varredura de bytes
            pass
    return _pdf_mentions_encryption(path)


def _open_pdf_reader(path: Path):
    """Retorna um ``PdfReader`` aberto ou ``None`` se pypdf não existir/falhar.

    A abertura roda com ``quiet_parser_logs()`` porque PDFs problemáticos
    geram avisos de diagnóstico da biblioteca antes do erro que nós mesmo
    reportamos (ver também ``validate_input_file``).
    """
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover - dependência opcional
        return None
    try:
        with quiet_parser_logs():
            return PdfReader(str(path))
    except Exception:  # noqa: BLE001 - PDF inválido: retorna None para validar
        return None


def _pdf_mentions_encryption(path: Path) -> bool:
    """Varredura por ``/Encrypt`` no cabeçalho/cauda (fallback sem pypdf)."""
    size = path.stat().st_size
    if size <= _MAX_TEXT_SCAN:
        data = path.read_bytes()
    else:
        data = _read_head(path, _TAIL_BYTES) + _read_tail(path, _TAIL_BYTES)
    return b"/Encrypt" in data


def _read_head(path: Path, size: int) -> bytes:
    with path.open("rb") as handle:
        return handle.read(size)


def _read_tail(path: Path, size: int) -> bytes:
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        offset = max(0, handle.tell() - size)
        handle.seek(offset)
        return handle.read()


def is_supported_extension(path: object) -> bool:
    """``True`` quando a extensão de ``path`` está na lista aceita."""
    suffix = Path(os.fspath(path)).suffix.lower()
    return suffix in SUPPORTED_EXTENSIONS

"""Exceções de domínio do ATS-Check.

Hierarquia centralizada para que a CLI (US-1.3) trate erros de entrada sem
exibir tracebacks e com códigos de saída distintos:
  * 2 = erro de entrada (arquivo, formato ou configuração)
  * 1 = erro interno / documento ilegível
"""

from __future__ import annotations


class AppError(Exception):
    """Erro esperado do domínio, com mensagem pronta para o usuário.

    As subclasses também herdam das exceções builtin quando isso é seguro
    (``FileNotFoundError``, ``PermissionError``, ``ValueError``) para que
    código legado e testes que capturam essas exceções continuem funcionando,
    ao mesmo tempo em que a CLI trata tudo como :class:`AppError`.
    """

    code = "app_error"
    exit_code = 1

    def __init__(self, message: str, *, details: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


class FileNotFoundAppError(AppError, FileNotFoundError):
    """Arquivo de entrada não existe ou não é um arquivo regular."""

    code = "file_not_found"
    exit_code = 2


class EmptyFileError(AppError, ValueError):
    """Arquivo existe mas está vazio (0 bytes) ou só tem espaços."""

    code = "empty_file"
    exit_code = 2


class UnsupportedFormatError(AppError, ValueError):
    """Extensão ou formato de entrada não suportado."""

    code = "unsupported_format"
    exit_code = 2


class EncryptedPDFError(AppError, ValueError):
    """PDF protegido por senha e, portanto, ilegível pelos parsers."""

    code = "encrypted_pdf"
    exit_code = 2


class InvalidConfigError(AppError, ValueError):
    """Configuração (YAML) ausente, malformada ou com valores inválidos."""

    code = "invalid_config"
    exit_code = 2


class InvalidDocumentError(AppError, ValueError):
    """Arquivo existe, mas não é um documento válido (ex.: .docx corrompido)."""

    code = "invalid_document"
    exit_code = 1


class PermissionDeniedError(AppError, PermissionError):
    """Arquivo existe, mas o processo não tem permissão de leitura."""

    code = "permission_denied"
    exit_code = 2


class InvalidFileError(AppError, ValueError):
    """Arquivo existe, mas está corrompido ou não corresponde à extensão."""

    code = "invalid_file"
    exit_code = 2


class UsageError(AppError, ValueError):
    """Uso incorreto da linha de comando (argumento obrigatório ou inválido)."""

    code = "usage_error"
    exit_code = 2


class InternalAppError(AppError):
    """Falha inesperada na aplicação (erro real, não do usuário)."""

    code = "internal_error"
    exit_code = 1

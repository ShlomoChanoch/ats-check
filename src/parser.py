"""Ingestão de descrições de vagas em arquivos texto e Markdown.

A função pública :func:`load_job_description` é a porta de entrada textual do
ATS-Check e é chamada pela flag ``--job`` da CLI (ver US-1.1). Ela lê o
arquivo local em UTF-8, com fallback explícito para cp1252/latin-1, rejeita
conteúdo vazio ou binário e remove apenas a sintaxe Markdown puramente
visual, preservando termos técnicos como ``C#``, ``C++``, ``.NET``, ``Node.js``
e ``CI/CD``.

O módulo usa apenas a biblioteca padrão e roda 100% offline.
"""

from __future__ import annotations

import re
import sys
import unicodedata
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P

try:  # pacote ``src.parser`` (import a partir da raiz do repositório)
    from .exceptions import (
        EmptyFileError,
        EncryptedPDFError,
        FileNotFoundAppError,
        InternalAppError,
        InvalidDocumentError,
        InvalidFileError,
        PermissionDeniedError,
        UnsupportedFormatError,
    )
except ImportError:  # ``parser`` como módulo raiz (``src/`` no sys.path)
    from exceptions import (  # type: ignore[no-redef]
        EmptyFileError,
        EncryptedPDFError,
        FileNotFoundAppError,
        InternalAppError,
        InvalidDocumentError,
        InvalidFileError,
        PermissionDeniedError,
        UnsupportedFormatError,
    )

__all__ = [
    "ParsedDocument",
    "extract_docx",
    "extract_pdf",
    "load_job_description",
    "normalize_text",
]

SUPPORTED_SUFFIXES = frozenset({".txt", ".md", ".markdown"})

# Assinaturas de arquivos binários comuns que um usuário pode mandar por
# engano em --job (PDF, DOCX/ZIP, imagem, etc.). São checadas antes de
# tentar decodificar como texto.
_BINARY_SIGNATURES = (
    b"%PDF-",
    b"PK\x03\x04",  # DOCX/PPTX/XLSX (ZIP)
    b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",  # DOC/XLS legacy (OLE2)
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",  # JPEG
    b"GIF8",
    b"RIFF",
    b"\x7fELF",
)


def _parse_markdown_heading(line: str) -> str | None:
    """Retorna o conteúdo de um heading Markdown, ou None."""
    leading = len(line) - len(line.lstrip(" "))
    if leading > 3:
        return None

    index = leading
    hashes = 0
    while index < len(line) and line[index] == "#" and hashes < 6:
        hashes += 1
        index += 1
    if hashes == 0:
        return None
    if index == len(line):
        return ""
    if line[index] in " \t":
        while index < len(line) and line[index] in " \t":
            index += 1
        return line[index:]
    if line[index] == "#":
        return None
    return line[index:]


# Diretivas de pré-processador de C/C++/C#: não são cabeçalhos Markdown e
# precisam sobreviver à limpeza (ex.: "#include <iostream>", "#nullable").
_PREPROCESSOR_RE = re.compile(
    r"^#{1,6}\s*(?:include|define|pragma|undef|if|ifdef|ifndef|else|elif|"
    r"endif|error|line|nullable|region|endregion|load|externalias|warning)\b",
    re.IGNORECASE,
)

_IMAGE_RE = re.compile(r"!\[([^\]\n]*)\]\([^)\n]*\)")
_LINK_RE = re.compile(r"\[([^\]\n]*)\]\([^)\n]*\)")
_REF_LINK_RE = re.compile(r"\[([^\]\n]*)\]\[[^\]\n]*\]")
_CODE_RE = re.compile(r"`([^`\n]*)`")
_STRONG_RE = re.compile(r"\*\*([^*\n]*)\*\*")
_HORIZONTAL_RULE_RE = re.compile(
    r"^(?:(?:\*[ \t]*){3,}|(?:_[ \t]*){3,}|(?:-[ \t]*){3,})$"
)


def _require_visible_text(path: Path, text: str) -> str:
    """Garante que o texto decodificado tem conteúdo visível."""
    if not text.strip():
        raise EmptyFileError(
            f"o arquivo da vaga está vazio ou só contém espaços: {path}"
        )
    return text


def _decode_job_file(path: Path, data: bytes) -> str:
    """Decodifica os bytes do arquivo, com fallback explícito e aviso."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return _require_visible_text(path, data.decode("utf-16"))

    for signature in _BINARY_SIGNATURES:
        if data.startswith(signature):
            raise InvalidFileError(
                f"o arquivo parece ser binário (início: {signature!r}); "
                f"informe uma descrição de vaga em texto (.txt ou .md): {path}"
            )

    if b"\x00" in data:
        raise InvalidFileError(
            f"o arquivo contém bytes NUL e parece binário; "
            f"informe uma descrição de vaga em texto (.txt ou .md): {path}"
        )

    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if encoding != "utf-8-sig":
            print(
                f"aviso: '{path}' não decodificou como UTF-8; lido com {encoding} "
                f"(alguns caracteres podem ter sido interpretados de forma diferente).",
                file=sys.stderr,
            )
        return _require_visible_text(path, text)

    text = data.decode("latin-1")
    print(
        f"aviso: '{path}' não decodificou como UTF-8 nem cp1252; "
        f"lido com latin-1 (acentos podem estar alterados).",
        file=sys.stderr,
    )
    return _require_visible_text(path, text)


def _strip_trailing_closing_hashes(content: str) -> str:
    """Remove hashes de fechamento precedidos de espaço/tab, preservando C#."""
    stripped = content.rstrip()
    if not stripped.endswith("#"):
        return content
    index = len(stripped) - 1
    while index >= 0 and stripped[index] == "#":
        index -= 1
    if index >= 0 and stripped[index] in " \t":
        return stripped[:index]
    return content


def _clean_markdown_line(line: str) -> str:
    """Remove marcações Markdown puramente visíveis de uma linha."""
    if _PREPROCESSOR_RE.match(line):
        return line.rstrip()

    if _HORIZONTAL_RULE_RE.match(line.strip()):
        return ""

    content = _parse_markdown_heading(line)
    if content is not None:
        # Remove hashes de fechamento ("Título ##"), mas preserva "#" dentro
        # de tokens como "C#" (que não vêm precedidos de espaço).
        content = _strip_trailing_closing_hashes(content)
        line = content.rstrip()

    line = _IMAGE_RE.sub(r"\1", line)
    line = _LINK_RE.sub(r"\1", line)
    line = _REF_LINK_RE.sub(r"\1", line)
    line = _CODE_RE.sub(r"\1", line)
    line = _STRONG_RE.sub(r"\1", line)
    return line.rstrip()


def _clean_markdown(text: str) -> str:
    """Aplica a limpeza Markdown preservando a estrutura de linhas."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_clean_markdown_line(line) for line in text.split("\n")]
    cleaned = "\n".join(lines)
    # Colapsa múltiplas linhas vazias em uma, sem apagar parágrafos.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip("\n")


def _strip_control_characters(text: str) -> str:
    """Remove controles C0/C1 que não são quebra de linha ou tabulação.

    A leitura em latin-1 (fallback para arquivos sem carta equivalente em
    cp1252) pode produzir caracteres de controle, como U+0081 para o byte
    0x81. Eles não são texto visível e não devem chegar ao matcher; quebras
    de linha e tabulações são preservadas porque estruturam o documento.
    """
    return "".join(
        ch for ch in text if ch in "\n\t" or unicodedata.category(ch) != "Cc"
    )


def load_job_description(path: str | Path) -> str:
    """Lê a descrição de vaga de ``.txt``/``.md`` e devolve texto limpo.

    Args:
        path: Caminho do arquivo de descrição (aceita ``str`` ou ``Path``).

    Returns:
        Texto do arquivo com codificação normalizada, final de linha LF,
        marcadores Markdown visíveis removidos, caracteres de controle
        invisíveis eliminados e espaços extras nas extremidades de linha
        removidos. Acentuação e a estrutura de linhas são preservadas.
        A normalização pesada (NFKC, colapso de espaços e reconferência de
        frases quebradas, US-2.4) é aplicada downstream; aqui a estrutura
        original das linhas é mantida de propósito.

    Raises:
        FileNotFoundError: Se o arquivo não existir.
        ValueError: Se a extensão não for suportada, o arquivo estiver vazio,
            parecer binário ou não contiver texto visível.
    """
    file_path = Path(path).expanduser()
    if not file_path.exists():
        raise FileNotFoundAppError(f"Arquivo da vaga não encontrado em {file_path}")
    if not file_path.is_file():
        raise FileNotFoundAppError(
            f"Caminho da vaga não é um arquivo regular: {file_path}"
        )

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise UnsupportedFormatError(
            f"Extensão não suportada para descrição de vaga: "
            f"{suffix or '(sem extensão)'} (use {supported})"
        )

    try:
        data = file_path.read_bytes()
    except PermissionError as exc:
        raise PermissionDeniedError(
            f"Sem permissão de leitura para o arquivo da vaga '{file_path}'."
        ) from exc
    except OSError as exc:
        raise InvalidFileError(
            f"Não foi possível ler o arquivo da vaga '{file_path}': "
            f"{exc.strerror or exc}"
        ) from exc

    text = _decode_job_file(file_path, data)
    # Remove controles antes da limpeza: um controle no fim de linha (ex.: U+0081
    # do fallback latin-1) impediria o strip de quebras finais do Markdown.
    cleaned = _clean_markdown(_strip_control_characters(text))
    if not cleaned.strip():
        raise EmptyFileError(f"o arquivo da vaga não contém texto visível: {file_path}")
    return cleaned


# ---------------------------------------------------------------------------
# Normalização textual (F2.4 / US-2.4)
# ---------------------------------------------------------------------------
#
# normalize_text() é uma função pura e determinística: recebe o texto cru
# (pdfplumber, python-docx ou .txt/.md) e devolve texto canônico que
# consome regras de ATS e o cálculo de palavras-chave sem perder acentuação
# PT-BR nem juntar palavras que deveriam ficar separadas.

# Qualquer espaço horizontal (spaces, tabs, NBSP etc.) que não seja quebra
# de linha vira um único espaço. NFKC já resolve boa parte disso.
_HORIZONTAL_RUN = re.compile(r"[^\S\n]+")

# Caracteres invisíveis/formatadores. O soft hyphen (U+00AD) é tratado antes:
# no fim de linha vira "-" (hifenização) e no meio de palavra é removido.
_INVISIBLE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")

# Linha "Rótulo: valor" em blocos de habilidades/contato: tratamos como
# estrutural para não colar duas colunas do texto extraído.
_LABELED_LINE = re.compile(r"^[^:\n]{1,60}:\s+\S")

# Marcadores de item de lista.
_LIST_MARKER = re.compile(r"^(?:[•‣▪◦∙·–—−*]|\d{1,3}[.)]\s+|[A-Za-z][.)]\s+|-[ \t]+)")

# Linha que começa com data (pode vir seguida de descrição): "dez/2025 –
# dez/2026 · Projetos..." é cabeçalho de experiência, não continuação da
# linha anterior.
_DATE_PREFIX = re.compile(
    r"^(?:"
    r"\d{1,2}[/.]\d{1,2}[/.]\d{2,4}"  # 01/02/2020, 1-2-20
    r"|\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?"  # 2020-01, 2020/01/02
    r"|[A-Za-z]{3,9}\.?\s*/?\s*\d{2,4}"  # dez/2025, Jan 2025
    r"|\d{1,2}\s+[A-Za-z]{3}\.?\s+\d{2,4}"  # 5 jan 2025
    r")(?=\s|$)"
)

# Cabeçalhos de seção conhecidos (PT/EN), sem dois-pontos final.
_HEADING_WORDS = frozenset(
    {
        "resumo",
        "summary",
        "perfil",
        "profile",
        "objetivo",
        "objective",
        "experiência",
        "experiencia",
        "experience",
        "work experience",
        "professional experience",
        "histórico profissional",
        "historico profesional",
        "experiência profissional",
        "experiencia profissional",
        "formação",
        "formacao",
        "education",
        "academic background",
        "formação acadêmica",
        "formacao academica",
        "habilidades",
        "skills",
        "technical skills",
        "hard skills",
        "habilidades técnicas",
        "habilidades tecnicas",
        "soft skills",
        "competências",
        "competencias",
        "competencies",
        "competências técnicas",
        "competencias tecnicas",
        "projetos",
        "projects",
        "projetos pessoais",
        "personal projects",
        "certificações",
        "certificacoes",
        "certifications",
        "credenciais",
        "certificações e cursos",
        "certificacoes e cursos",
        "contato",
        "contact",
        "informações de contato",
        "informacoes de contato",
        "informações pessoais",
        "informacoes pessoais",
        "dados pessoais",
        "idiomas",
        "languages",
        "conhecimentos",
        "knowledge",
        "resumo profissional",
        "resumo pessoal",
        "perfil profissional",
        "objetivo profissional",
        "recursos humanos",
        "education and training",
        "training",
        "publicações",
        "publications",
        "conquistas",
        "achievements",
        "ativos",
        "activities",
        "voluntariado",
        "volunteer",
        "interesses",
        "interests",
        "educação",
        "educacao",
        "cursos",
        "courses",
        "reconhecimento e comunidade",
        "formation",
        "degrees",
    }
)

# Linha curta em caixa alta costuma ser cabeçalho de seção.
_ALL_CAPS_MAX_LEN = 60
# Linha longa o suficiente para supor quebra de linha do layout.
_WRAP_MIN_LEN = 60


@dataclass
class ParsedDocument:
    """Documento extraído, com texto cru e texto normalizado.

    Attributes:
        raw_text: texto exatamente como saído do parser de arquivo.
        normalized_text: resultado de :func:`normalize_text` sobre ``raw_text``.
        source_type: ``"pdf"``, ``"docx"`` ou ``"txt"``/``"md"``.
        alerts: alertas/avisos (ex.: PDF baseado em imagem).
        metadata: dados extras (páginas, tabelas etc.).
    """

    raw_text: str
    normalized_text: str
    source_type: str
    alerts: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _clean_line(line: str) -> str:
    """Remove espaços horizontais redundantes e as bordas de uma linha."""
    return _HORIZONTAL_RUN.sub(" ", line).strip()


def _is_heading(line: str) -> bool:
    """Cabeçalho de seção em linha própria (PT/EN, com ou sem ':')."""
    core = line.strip()
    if not core:
        return False
    if core.endswith(":") and len(core) <= 80:
        return True
    key = core.rstrip(":").strip().rstrip(".").strip().casefold()
    if key in _HEADING_WORDS:
        return True
    return (
        core.isupper()
        and len(core) <= _ALL_CAPS_MAX_LEN
        and any(ch.isalpha() for ch in core)
    )


def _is_list_item(line: str) -> bool:
    """Item de lista (marcador, numeração ou entrada com data)."""
    # Linha que é só um traço: marcador de lista vazio ou separador. Sem
    # isso, `_ends_with_hyphen` a trataria como hifenização e comeria o
    # traço ao juntar a linha seguinte, gerando saída diferente na 2ª chamada.
    if line.strip() in {"-", "--", "—"}:
        return True
    return bool(_LIST_MARKER.match(line)) or bool(_DATE_PREFIX.match(line))


def _ends_with_hyphen(line: str) -> bool:
    """True se o hífen final é hifenização, não um separador espaçado."""
    return line.endswith("-") and not line.endswith((" -", "--"))


def _is_labeled(line: str) -> bool:
    """Linha 'Rótulo: valor' (blocos de habilidades/contato)."""
    return bool(_LABELED_LINE.match(line))


def _should_join(previous: str, following: str) -> bool:
    """A quebra entre ``previous`` e ``following`` é acidental (frase quebrada)?"""
    if _is_heading(previous) or _is_labeled(previous) or _is_list_item(previous):
        return False
    if _is_heading(following) or _is_labeled(following) or _is_list_item(following):
        return False

    # Hifenização no fim da linha: "desenvolv-" + "imento". Só é hifenização
    # quando a continuação começa minúscula; se começa com maiúscula/dígito,
    # o "-" é separador e juntaria palavras erradas.
    if _ends_with_hyphen(previous):
        return following[:1].islower()

    # Fim de frase/parágrafo: não junta.
    if previous.endswith((".", "!", "?", ";", ":", "…")):
        return False

    # Continuação minúscula/dígito/abre parêntese: quase sempre a mesma frase.
    # Começo com maiúscula em linha curta é tratado como novo bloco (título,
    # nome, empresa etc.); linha longa seguida de maiúscula também, para não
    # colar entradas distintas (ex.: duas formações) extraídas de PDF.
    first = following[:1]
    return first.islower() or first.isdigit() or first in "([{\"'"


def _join_lines(previous: str, following: str) -> str:
    """Junta duas linhas, removendo a hifenização quando houver."""
    if _ends_with_hyphen(previous):
        return previous[:-1] + following
    return f"{previous} {following}"


def _rejoin(lines: list[str]) -> list[str]:
    """Reconecta frases quebradas, mantendo parágrafos, cabeçalhos e listas."""
    merged: list[str] = []
    i = 0
    total = len(lines)

    while i < total:
        line = lines[i]
        if line == "":
            # Quebra de parágrafo: preserva uma única linha em branco.
            if merged and merged[-1] != "":
                merged.append("")
            i += 1
            continue

        if i + 1 < total and lines[i + 1] != "" and _should_join(line, lines[i + 1]):
            combined = _join_lines(line, lines[i + 1])
            j = i + 1
            while (
                j + 1 < total
                and lines[j + 1] != ""
                and _should_join(combined, lines[j + 1])
            ):
                combined = _join_lines(combined, lines[j + 1])
                j += 1
            merged.append(combined)
            i = j + 1
            continue

        merged.append(line)
        i += 1

    # Colapsa múltiplas linhas em branco em uma só e tira bordas.
    collapsed: list[str] = []
    for line in merged:
        if line == "":
            if collapsed and collapsed[-1] != "":
                collapsed.append("")
        else:
            collapsed.append(line)
    while collapsed and collapsed[-1] == "":
        collapsed.pop()
    return collapsed


def normalize_text(raw_text: str) -> str:
    """Normaliza texto extraído, preservando acentuação e estrutura.

    Ordem de aplicação:

    1. ``unicodedata.normalize("NFKC", ...)`` — resolve ligaduras de PDF
       (``ﬁ`` -> ``fi``, ``ﬂ`` -> ``fl``) e mantém acentos pré-compostos
       (``Experiência`` continua ``Experiência``);
    2. unifica quebras de linha (``\\r\\n``, ``\\r``, ``\\u2028``/``\\u2029``,
       form feed) e remove caracteres invisíveis;
    3. colapsa espaços horizontais (incluindo tabs) e remove espaços de borda;
    4. reconecta quebras de linha acidentadas, sem juntar parágrafos,
       cabeçalhos, itens de lista ou entradas datadas.

    Args:
        raw_text: texto bruto a normalizar.

    Returns:
        Texto normalizado, sem quebra de linha no final, com parágrafos
        separados por uma linha em branco.

    Raises:
        TypeError: se ``raw_text`` não for uma ``str``.

    Examples:
        >>> normalize_text("Nome    Sobrenome")
        'Nome Sobrenome'
        >>> normalize_text("Experiência em informática")
        'Experiência em informática'
        >>> normalize_text("ﬁle ﬂow")
        'file flow'
    """
    if not isinstance(raw_text, str):
        raise TypeError(f"raw_text deve ser str, recebido {type(raw_text).__name__}")

    if not raw_text.strip():
        return ""

    # NFKC resolve ligaduras e mantém acentuação PT-BR pré-composta.
    text = unicodedata.normalize("NFKC", raw_text)

    # Quebras de linha canônicas.
    text = (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u2028", "\n")
        .replace("\u2029", "\n")
        .replace("\f", "\n")
    )

    # Soft hyphen no fim de linha é hifenização; no meio de palavra (ou no
    # início de linha) é invisível e deve ser removido. Remover todos os
    # restantes é importante para a idempotência: se um \u00ad sobrevivesse à
    # primeira chamada, a segunda o converteria em "-" no fim do texto.
    text = re.sub(r"\u00ad(?=\n|$)", "-", text)
    text = text.replace("\u00ad", "")
    text = _INVISIBLE.sub("", text)

    # Colapsa espaços/tabs/NBSP (mas não quebras de linha).
    text = _HORIZONTAL_RUN.sub(" ", text)

    lines = [_clean_line(line) for line in text.split("\n")]
    return "\n".join(_rejoin(lines))


# ---------------------------------------------------------------------------
# Extração de currículos em PDF (F2.1 / US-2.1)
# ---------------------------------------------------------------------------

_PDF_SUFFIX = ".pdf"
_PDF_MIN_CHARS = 100
_PDF_IMAGE_ALERT = "PDF baseado em imagem ou texto insuficiente (< 100 caracteres)"


def _validate_pdf_path(path: Path) -> None:
    """Valida existência, tipo, tamanho e extensão antes de abrir o PDF."""
    if not path.exists():
        raise FileNotFoundAppError(f"Arquivo de currículo não encontrado em {path}")
    if not path.is_file():
        raise FileNotFoundAppError(f"Caminho não é um arquivo: {path}")
    if path.stat().st_size == 0:
        raise EmptyFileError(f"Arquivo de currículo está vazio (0 bytes): {path}")
    if path.suffix.lower() != _PDF_SUFFIX:
        suffix = path.suffix or "(sem extensão)"
        raise UnsupportedFormatError(
            f"Formato não suportado para currículo: '{suffix}'. Use .pdf."
        )


def _pdf_has_encryption_marker(path: Path) -> bool:
    """Detecta /Encrypt no conteúdo sem depender de biblioteca de leitura."""
    try:
        with path.open("rb") as handle:
            return b"/Encrypt" in handle.read()
    except OSError:
        return False


def _validate_pdf_with_pypdf(pdf_path: Path) -> None:
    """Valida o PDF com pypdf (quando disponível) antes de extrair.

    O pdfplumber tem fallback que conserta estruturas quebradas; o pypdf
    rejeita arquivo inválido, preservando o contrato de erro para PDFs
    corrompidos. Se pypdf não estiver instalado, a validação segue com o
    pdfplumber (a dependência declarada).
    """
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError:
        return
    try:
        reader = PdfReader(str(pdf_path))
        _ = len(reader.pages)
    except Exception as exc:
        if _pdf_has_encryption_marker(pdf_path):
            raise EncryptedPDFError(
                f"o PDF em {pdf_path} está criptografado/protegido por senha e "
                "não pode ser lido por parsers ATS"
            ) from exc
        raise InvalidFileError(
            f"o PDF em {pdf_path} parece corrompido, incompleto ou não é um "
            f"PDF válido ({exc}); exporte o arquivo novamente de um editor "
            "ou verifique se o download foi concluído"
        ) from exc


def extract_pdf(path: Path | str) -> ParsedDocument:
    """Extrai texto de um PDF, página por página, em ordem de leitura.

    Args:
        path: Caminho do .pdf (aceita ``str`` ou ``Path``).

    Returns:
        :class:`ParsedDocument` com ``raw_text`` (páginas separadas por ``"\\n"``,
        sem normalização), ``normalized_text`` (saída de
        :func:`normalize_text`), ``source_type="pdf"``, alertas e metadata com
        ``page_count`` e ``char_count``. Se o texto extraído tiver menos de
        100 caracteres, adiciona o alerta crítico de PDF baseado em imagem
        (retorna o documento; não levanta exceção).

    Raises:
        FileNotFoundAppError: Arquivo inexistente ou caminho não regular.
        EmptyFileError: Arquivo com 0 bytes.
        UnsupportedFormatError: Extensão diferente de .pdf.
        EncryptedPDFError: PDF protegido por senha.
        InvalidFileError: PDF corrompido ou não é um PDF válido.
    """
    pdf_path = Path(path).expanduser()
    _validate_pdf_path(pdf_path)
    if _pdf_has_encryption_marker(pdf_path):
        raise EncryptedPDFError(
            f"o PDF em {pdf_path} está criptografado/protegido por senha e "
            "não pode ser lido por parsers ATS"
        )

    _validate_pdf_with_pypdf(pdf_path)

    try:
        import pdfplumber
    except ImportError as exc:  # pragma: no cover - dependência de runtime
        raise InternalAppError(
            "a leitura de PDFs requer a dependência 'pdfplumber', que não está "
            "instalada."
        ) from exc

    try:
        with pdfplumber.open(pdf_path) as pdf:
            page_count = len(pdf.pages)
            raw_text = "\n".join((page.extract_text() or "") for page in pdf.pages)
    except Exception as exc:
        if _pdf_has_encryption_marker(pdf_path):
            raise EncryptedPDFError(
                f"o PDF em {pdf_path} está criptografado/protegido por senha e "
                "não pode ser lido por parsers ATS"
            ) from exc
        raise InvalidFileError(
            f"o PDF em {pdf_path} parece corrompido, incompleto ou não é um "
            f"PDF válido ({exc}); exporte o arquivo novamente de um editor "
            "ou verifique se o download foi concluído"
        ) from exc

    normalized_text = normalize_text(raw_text)
    alerts: list[str] = []
    if len(normalized_text.strip()) < _PDF_MIN_CHARS:
        alerts.append(_PDF_IMAGE_ALERT)

    metadata = {
        "page_count": page_count,
        "char_count": len(raw_text.strip()),
    }

    return ParsedDocument(
        raw_text=raw_text,
        normalized_text=normalized_text,
        source_type="pdf",
        alerts=alerts,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Extração de currículos em DOCX (F2.2 / US-2.2)
# ---------------------------------------------------------------------------
#
# `extract_docx` percorre `document.element.body` com `iterchildren()` e emite
# cada `CT_P` (parágrafo) e `CT_Tbl` (tabela) na posição em que aparecem.
# Isso evita o erro clássico de usar `document.paragraphs` + `document.tables`,
# que joga todas as tabelas para o fim do texto.

_DOCX_SUFFIX = ".docx"


def extract_docx(path: Path) -> ParsedDocument:
    """Extrai parágrafos e tabelas de um .docx na ordem documental.

    Args:
        path: Caminho do arquivo .docx (aceita ``str`` ou ``Path``).

    Returns:
        :class:`ParsedDocument` com ``raw_text`` (blocos separados por ``"\\n"``,
        sem normalização), ``normalized_text`` (saída de
        :func:`normalize_text`), ``source_type="docx"``, alertas e metadata
        com ``table_count``, ``has_tables`` e ``paragraph_count``.

    Raises:
        FileNotFoundAppError: Arquivo inexistente ou caminho não regular.
        EmptyFileError: Arquivo com 0 bytes.
        UnsupportedFormatError: Extensão diferente de .docx.
        InvalidDocumentError: .docx corrompido ou sem parte principal.
    """
    docx_path = Path(path).expanduser()
    _validate_docx_path(docx_path)

    try:
        document = Document(docx_path)
    except (PackageNotFoundError, zipfile.BadZipFile, OSError) as exc:
        raise InvalidDocumentError(
            f"Não foi possível ler o arquivo .docx: {docx_path}. "
            "O arquivo pode estar corrompido ou não ser um Word válido."
        ) from exc

    body = document.element.body
    blocks = _docx_blocks_from_element(body)
    raw_text = "\n".join(blocks)
    normalized_text = normalize_text(raw_text)

    table_count = sum(1 for _ in body.iter() if isinstance(_, CT_Tbl))
    paragraph_count = sum(1 for child in body.iterchildren() if isinstance(child, CT_P))

    alerts: list[str] = []
    if not normalized_text.strip():
        alerts.append("DOCX sem texto extraível (apenas imagens ou nós vazios).")

    metadata = {
        "table_count": table_count,
        "has_tables": table_count > 0,
        "paragraph_count": paragraph_count,
    }

    return ParsedDocument(
        raw_text=raw_text,
        normalized_text=normalized_text,
        source_type="docx",
        alerts=alerts,
        metadata=metadata,
    )


def _validate_docx_path(path: Path) -> None:
    """Valida existência, tipo, tamanho e extensão antes de abrir o arquivo."""
    if not path.exists():
        raise FileNotFoundAppError(f"Arquivo de currículo não encontrado em {path}")
    if not path.is_file():
        raise FileNotFoundAppError(f"Caminho não é um arquivo: {path}")
    if path.stat().st_size == 0:
        raise EmptyFileError(f"Arquivo de currículo está vazio (0 bytes): {path}")
    if path.suffix.lower() != _DOCX_SUFFIX:
        suffix = path.suffix or "(sem extensão)"
        raise UnsupportedFormatError(
            f"Formato não suportado para currículo: '{suffix}'. Use .docx "
            "(Word, Google Docs ou LibreOffice)."
        )


def _docx_blocks_from_element(element: Any) -> list[str]:
    """Retorna os blocos de texto de um elemento XML em ordem documental.

    Apenas filhos diretos são considerados, para que parágrafos e tabelas
    permaneçam intercalados. Nós vazios são ignorados.
    """
    blocks: list[str] = []
    for child in element.iterchildren():
        if isinstance(child, CT_P):
            text = child.text or ""
            if text.strip():
                blocks.append(text)
        elif isinstance(child, CT_Tbl):
            table_text = _docx_table_to_text(child)
            if table_text.strip():
                blocks.append(table_text)
    return blocks


def _docx_table_to_text(table: CT_Tbl) -> str:
    """Converte uma tabela em linhas de texto, células separadas por " | "."""
    rows: list[str] = []
    for row in table.tr_lst:
        cells: list[str] = []
        seen: set[int] = set()
        for tc in row.tc_lst:
            # Células mescladas podem ser repetidas pela API; a célula real
            # deve aparecer uma única vez na leitura.
            key = id(tc)
            if key in seen:
                continue
            seen.add(key)
            cells.append(_docx_flatten(_docx_blocks_from_element(tc)))
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _docx_flatten(blocks: list[str]) -> str:
    """Achata blocos (inclusive tabelas aninhadas) em uma única linha."""
    return re.sub(r"\s+", " ", " ".join(blocks)).strip()

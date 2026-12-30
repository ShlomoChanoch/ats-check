"""Gera os fixtures de PDF usados pelos testes (F2.1 / US-2.1).

Nenhuma dependência externa: os PDFs são montados manualmente em PDF 1.4,
com uma fonte Type1 padrão (Helvetica) para os textuais e um XObject de
imagem (RGB, FlateDecode) para o fixture "imagem", que não tem camada de
texto.

Uso:
    python3 tests/make_fixtures.py

Saídas:
    tests/fixtures/cv_text.pdf      — 2 páginas, texto selecionável (> 500 chars)
    tests/fixtures/cv_image.pdf     — 1 página, apenas imagem (0 caracteres)
    data/input/cv.pdf               — cópia do textual para os exemplos do gherkin
    data/input/cv_scan.pdf         — cópia da imagem para os exemplos do gherkin
    data/input/cv.docx             — currículo com parágrafos e tabela de habilidades
                                     (F2.2 / US-2.2; requer python-docx)
"""

from __future__ import annotations

import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
DATA_INPUT = REPO_ROOT / "data" / "input"

PAGE_WIDTH = 595
PAGE_HEIGHT = 842
MARGIN = 50
FONT_SIZE = 11
LEADING = 15

# Texto com acentuação PT-BR e quebras de página reais (2 páginas).
PAGE_1_LINES = [
    "Currículo — João Carlos da Silva",
    "Desenvolvedor Backend Sênior | Python, Django, AWS",
    "",
    "Resumo profissional",
    "Desenvolvedor de software com 8 anos de experiência em aplicações",
    "Python e Django, APIs REST, integrações com serviços de nuvem e",
    "automação de pipelines de CI/CD. Foco em qualidade de código, testes",
    "automatizados e observabilidade de sistemas em produção.",
    "",
    "Experiência profissional",
    "Senior Backend Engineer — Northwind Technologies (2021–2026)",
    "Desenvolvimento de microsserviços em Python/Django, transformação de",
    "processos manuais em automação e redução de incidentes em produção.",
    "",
    "Formação acadêmica",
    "Bacharelado em Sistemas de Informação — Universidade Federal (2015–2019)",
]

PAGE_2_LINES = [
    "Habilidades técnicas",
    "Python, Django, DRF, PostgreSQL, Redis, AWS (S3, Lambda, EC2), Docker,",
    "Kubernetes, GitHub Actions, SQL avançado, pytest, Git e Linux.",
    "",
    "Projetos",
    "Pipeline de deploy contínuo para 40 serviços; migração de banco de",
    "dados para PostgreSQL com zero de downtime; plataforma de ingestão",
    "de eventos com Kafka e monitoramento em Grafana.",
    "",
    "Idiomas",
    "Português (nativo), Inglês (avançado), Espanhol (intermediário)",
]

IMAGE_PIXELS_W = 160
IMAGE_PIXELS_H = 220


def _pdf_text_string(text: str) -> str:
    """Escapa uma string literal de PDF (parênteses e barras)."""
    return (
        text.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
        .encode("cp1252", "replace")
        .decode("latin-1")
    )


def _content_stream(lines: list[str]) -> bytes:
    """Monta o conteúdo de uma página com texto (uma linha por Tj/T*)."""
    body = [
        "BT",
        f"/F1 {FONT_SIZE} Tf",
        f"{LEADING} TL",
        f"1 0 0 1 {MARGIN} {PAGE_HEIGHT - MARGIN} Tm",
    ]
    for line in lines:
        if line == "":
            body.append("T*")
            continue
        body.append(f"({_pdf_text_string(line)}) Tj")
        body.append("T*")
    body.append("ET")
    return "\n".join(body).encode("latin-1", "replace")


def _font_object() -> bytes:
    return (
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
        b"/Encoding /WinAnsiEncoding >>"
    )


def _image_stream() -> bytes:
    """Cria uma imagem RGB simples (gradiente com faixas de cor)."""
    rows = bytearray()
    for y in range(IMAGE_PIXELS_H):
        for x in range(IMAGE_PIXELS_W):
            value = (x * 255) // max(IMAGE_PIXELS_W - 1, 1)
            band = (y // 50) % 2
            red = min(255, value + (40 if band else 0))
            green = min(255, value // 2)
            blue = min(255, 255 - value // 3)
            rows.extend((red, green, blue))
    return zlib.compress(bytes(rows), 9)


def _build_pdf(pages: list[tuple[bytes, bytes]]) -> bytes:
    """Monta um PDF 1.4 com páginas ``(conteúdo, recursos)``.

    O catálogo (objeto 1) e a árvore de páginas (objeto 2) são criados
    antes dos demais objetos e substituídos ao final, com os IDs reais.
    """
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    pages_id = add(b"<< /Type /Pages /Kids [] /Count 0 >>")
    catalog_id = add(b"<< /Type /Catalog /Pages 0 0 R >>")
    add(_font_object())

    page_ids: list[int] = []
    content_ids: list[int] = []
    for content, resources in pages:
        content_id = add(
            b"<< /Length "
            + str(len(content)).encode()
            + b" >>\nstream\n"
            + content
            + b"\nendstream"
        )
        page_id = add(
            b"<< /Type /Page /Parent "
            + f"{pages_id} 0 R ".encode()
            + b"/MediaBox [0 0 "
            + f"{PAGE_WIDTH} {PAGE_HEIGHT}".encode()
            + b"] /Resources "
            + resources
            + b" /Contents "
            + f"{content_id} 0 R >>".encode()
        )
        page_ids.append(page_id)
        content_ids.append(content_id)

    kids = b" ".join(f"{page_id} 0 R".encode() for page_id in page_ids)
    objects[pages_id - 1] = (
        b"<< /Type /Pages /Kids ["
        + kids
        + b"] /Count "
        + str(len(page_ids)).encode()
        + b" >>"
    )
    objects[catalog_id - 1] = (
        b"<< /Type /Catalog /Pages " + f"{pages_id} 0 R".encode() + b" >>"
    )

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode()
        out += body
        out += b"\nendobj\n"
    xref_offset = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode()
    return bytes(out)


def build_text_pdf() -> bytes:
    """PDF de duas páginas com texto selecionável (> 500 caracteres)."""
    resources = b"<< /Font << /F1 3 0 R >> >>"
    return _build_pdf(
        [
            (_content_stream(PAGE_1_LINES), resources),
            (_content_stream(PAGE_2_LINES), resources),
        ]
    )


def build_image_pdf() -> bytes:
    """PDF de uma página só com imagem (sem texto extraível)."""
    image = _image_stream()
    content = b"q\n200 0 0 280 50 500 cm\n/Im0 Do\nQ\n"
    resources = b"<< /XObject << /Im0 3 0 R >> >>"
    return _build_image_pdf(image, content, resources)


def _build_image_pdf(image: bytes, content: bytes, resources: bytes) -> bytes:
    """PDF de uma página com um XObject de imagem (objeto 3)."""
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [] /Count 0 >>",
        (
            b"<< /Type /XObject /Subtype /Image /Width "
            + str(IMAGE_PIXELS_W).encode()
            + b" /Height "
            + str(IMAGE_PIXELS_H).encode()
            + b" /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length "
            + str(len(image)).encode()
            + b" >>\nstream\n"
            + image
            + b"\nendstream"
        ),
    ]
    content_id = 4
    page_id = 5
    objects.append(
        b"<< /Length "
        + str(len(content)).encode()
        + b" >>\nstream\n"
        + content
        + b"\nendstream"
    )
    objects.append(
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 "
        + f"{PAGE_WIDTH} {PAGE_HEIGHT}".encode()
        + b"] /Resources "
        + resources
        + b" /Contents "
        + f"{content_id} 0 R >>".encode()
    )
    objects[1] = (
        b"<< /Type /Pages /Kids [" + f"{page_id} 0 R".encode() + b"] /Count 1 >>"
    )
    objects[page_id - 1] = (
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 "
        + f"{PAGE_WIDTH} {PAGE_HEIGHT}".encode()
        + b"] /Resources "
        + resources
        + b" /Contents "
        + f"{content_id} 0 R >>".encode()
    )

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode()
        out += body
        out += b"\nendobj\n"
    xref_offset = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode()
    return bytes(out)


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    DATA_INPUT.mkdir(parents=True, exist_ok=True)

    text_pdf = build_text_pdf()
    image_pdf = build_image_pdf()

    (FIXTURES / "cv_text.pdf").write_bytes(text_pdf)
    (FIXTURES / "cv_image.pdf").write_bytes(image_pdf)
    (DATA_INPUT / "cv.pdf").write_bytes(text_pdf)
    (DATA_INPUT / "cv_scan.pdf").write_bytes(image_pdf)

    # Requer python-docx (dependência do projeto); o resto dos fixtures não.
    from docx import Document

    document = Document()
    for line in PAGE_1_LINES:
        document.add_paragraph(line)
    document.add_paragraph("Habilidades técnicas")
    skills = [
        ["Habilidade", "Nível"],
        ["Python / Django", "Avançado"],
        ["PostgreSQL / Redis", "Avançado"],
        ["AWS (S3, Lambda, EC2)", "Intermediário"],
        ["Docker / Kubernetes", "Intermediário"],
        ["GitHub Actions / SQL", "Intermediário"],
        ["pytest / Git / Linux", "Básico"],
    ]
    table = document.add_table(rows=len(skills), cols=2)
    table.style = "Table Grid"
    for i, row in enumerate(skills):
        for j, value in enumerate(row):
            table.cell(i, j).text = value
    for line in PAGE_2_LINES[2:]:
        document.add_paragraph(line)
    docx_path = DATA_INPUT / "cv.docx"
    document.save(docx_path)

    print(
        f"texto:  {len(text_pdf)} bytes, "
        f"{sum(len(line) for line in PAGE_1_LINES + PAGE_2_LINES)} chars de fonte"
    )
    print(f"imagem: {len(image_pdf)} bytes")
    print(f"docx:   {docx_path.stat().st_size} bytes, 1 tabela de habilidades")


if __name__ == "__main__":
    main()

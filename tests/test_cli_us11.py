"""Contratos de ponta a ponta da US-1.1 (interface de linha de comando).

Verifica o caminho real da CLI, e não só o parser de argumentos: ajuda/version,
defaults (``--format md`` e ``--lang pt``), relatório Markdown/JSON com os
caminhos de entrada, ``--dump-raw`` e a rejeição de valores fora dos enums.

Roda com pytest:
    uv run pytest tests/test_cli_us11.py -q
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

from src import cli

CV_TEXT = (
    "Currículo — Teste da Abertura\n"
    "Desenvolvedor Backend Sênior | Python, Django, AWS\n"
    "\n"
    "Resumo profissional\n"
    "Desenvolvedor de software com 8 anos de experiência em aplicações\n"
    "Python e Django, APIs REST e automação de pipelines de CI/CD.\n"
    "Foco em qualidade de código, testes automatizados e observabilidade.\n"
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
    "MARCA-ZEIRO-DO-CURRICULO\n"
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


def run_cli(*args: str) -> tuple[int, str, str]:
    """Executa a CLI in-process e devolve (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    code: int | None = None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli.main(list(args))
        except SystemExit as exc:  # argparse: --help/--version/uso inválido
            code = exc.code
    assert code is not None
    return code, out.getvalue(), err.getvalue()


def write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    resume = tmp_path / "cv.txt"
    job = tmp_path / "vaga.txt"
    resume.write_text(CV_TEXT, encoding="utf-8")
    job.write_text(JOB_TEXT, encoding="utf-8")
    return resume, job


def test_help_and_version_exit_zero() -> None:
    code, out, err = run_cli("--help")
    assert code == 0
    assert err == ""
    assert "--resume" in out
    assert "--job" in out
    assert "--format" in out

    code, out, err = run_cli("--version")
    assert code == 0
    assert err == ""
    assert out.strip() == "ats-check 0.1.0"


def test_defaults_are_markdown_and_portuguese(tmp_path: Path) -> None:
    resume, job = write_inputs(tmp_path)
    out = tmp_path / "relatorio.md"

    code, stdout, stderr = run_cli(
        "--resume",
        str(resume),
        "--job",
        str(job),
        "--out",
        str(out),
    )

    assert code == 0, stderr
    assert "(md)" in stdout, "o formato default deveria ser md"
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Relatório ATS-Check")
    assert "**Idioma:** pt" in text, "o idioma default deveria ser pt"
    assert '"schema_version"' not in text, "o default não deveria gerar JSON"


def test_markdown_report_contains_inputs_and_creates_dirs(tmp_path: Path) -> None:
    resume, job = write_inputs(tmp_path)
    out = tmp_path / "out" / "deep" / "relatorio.md"

    code, _stdout, stderr = run_cli(
        "--resume",
        str(resume),
        "--job",
        str(job),
        "--out",
        str(out),
    )

    assert code == 0, stderr
    assert out.is_file(), "o relatório não foi gravado"
    text = out.read_text(encoding="utf-8")
    assert f"**Currículo:** {resume}" in text
    assert f"**Vaga:** {job}" in text
    assert "**Currículo:** n/d" not in text
    assert "**Vaga:** n/d" not in text


def test_out_directory_warns_and_prints_summary(tmp_path: Path) -> None:
    resume, job = write_inputs(tmp_path)
    out_dir = tmp_path / "outdir"
    out_dir.mkdir()

    code, stdout, stderr = run_cli(
        "--resume",
        str(resume),
        "--job",
        str(job),
        "--out",
        str(out_dir),
    )

    assert code == 0
    assert "Aviso: --out aponta para um diretório" in stderr
    assert "ATS-Check — resumo" in stdout
    assert "Score de Compatibilidade:" in stdout
    assert list(out_dir.iterdir()) == [], "nada deveria ser gravado no diretório"


def test_json_report_is_valid_and_contains_inputs(tmp_path: Path) -> None:
    resume, job = write_inputs(tmp_path)
    out = tmp_path / "relatorio.json"

    code, _stdout, stderr = run_cli(
        "--resume",
        str(resume),
        "--job",
        str(job),
        "--out",
        str(out),
        "--format",
        "json",
    )

    assert code == 0, stderr
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["ats_parsing"]["resume"] == str(resume)
    assert data["ats_parsing"]["job"] == str(job)
    assert data["ats_parsing"]["language"] == "pt"
    assert 0 <= data["job_match"]["total_score"] <= 100


def test_lang_en_is_accepted(tmp_path: Path) -> None:
    resume, job = write_inputs(tmp_path)
    out = tmp_path / "relatorio-en.md"

    code, _stdout, stderr = run_cli(
        "--resume",
        str(resume),
        "--job",
        str(job),
        "--out",
        str(out),
        "--lang",
        "en",
    )

    assert code == 0, stderr
    assert "**Idioma:** en" in out.read_text(encoding="utf-8")


def test_dump_raw_prints_block_and_writes_sidecar(tmp_path: Path) -> None:
    resume, job = write_inputs(tmp_path)
    out = tmp_path / "relatorio.md"

    code, stdout, stderr = run_cli(
        "--resume",
        str(resume),
        "--job",
        str(job),
        "--out",
        str(out),
        "--dump-raw",
    )

    assert code == 0, stderr
    assert "===== INÍCIO DO TEXTO CRU (--dump-raw) =====" in stdout
    assert "===== FIM DO TEXTO CRU (--dump-raw) =====" in stdout
    sidecar = out.with_name(f"{out.stem}.raw.txt")
    assert sidecar.is_file(), "sidecar de texto cru não foi gravado"
    raw = sidecar.read_text(encoding="utf-8")
    assert "MARCA-ZEIRO-DO-CURRICULO" in raw
    assert "MARCA-ZEIRO-DO-CURRICULO" in stdout


def test_invalid_format_is_usage_error(tmp_path: Path) -> None:
    resume, job = write_inputs(tmp_path)

    code, stdout, stderr = run_cli(
        "--resume",
        str(resume),
        "--job",
        str(job),
        "--format",
        "pdf",
    )

    assert code == 2
    assert stdout == ""
    assert "invalid choice" in stderr
    assert "--format" in stderr
    assert "Traceback" not in stderr

"""Regressão do contrato cli.py <-> compute_match_score (US-1.1/F4.3).

Garante que textos crus com stack explícita não caem em 0/0 com nota neutra
de 50, que o CLI preenche stack/keywords no relatório e que Cargo usa
título/resumo curados sem reescrever o TF-IDF.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

from src import cli
from src.config_loader import load_weights_config
from src.job_cv_input import build_match_inputs
from src.matcher import compute_match_score

WEIGHTS_PATH = Path(__file__).resolve().parents[1] / "config" / "weights.yaml"

JOB_STACK_TEXT = """### 🎯 Cargo
DevOps Pleno
### 📊 Nível de Experiência
Pleno
### 🛠️ Stack/Tecnologias
Kubernetes, Docker, Prometheus, Linux
"""

CV_STACK_TEXT = """Jane Doe
Cloud DevOps Engineer | Kubernetes, Docker, Prometheus
RESUMO
Engenheiro de DevOps com experiência em containers, CI/CD e observabilidade.
COMPETÊNCIAS
Kubernetes, Docker, Prometheus, Terraform
"""

JOB_FULL_TEXT = (
    JOB_STACK_TEXT
    + """## Responsabilidades
- Operar ambientes Kubernetes em OCI
- Automatizar pipelines CI/CD
- Acompanhar observabilidade com Prometheus
## Requisitos
- 3+ anos com Docker e Linux
- Experiência com Terraform é diferencial
## Benefícios
- Home office
- Plano de saúde
- Participação em lucros
"""
)

CV_FULL_TEXT = (
    CV_STACK_TEXT
    + """EXPERIÊNCIA
Senior Engineer — Northwind Technologies (2021–2026)
Microsserviços em Python, containers e pipelines de CI/CD.
FORMAÇÃO
Bacharelado em Sistemas de Informação — Universidade Federal (2015–2019)
IDIOMAS
Inglês avançado
"""
)


def _run_cli(*args: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


def test_text_only_inputs_do_not_fall_into_zero_zero_neutral() -> None:
    weights = load_weights_config(WEIGHTS_PATH)
    inputs = build_match_inputs(
        {"text": JOB_STACK_TEXT},
        {"text": CV_STACK_TEXT},
        tech_weights=weights.technologies,
    )

    assert inputs.job["title"] == "DevOps Pleno"
    assert (
        inputs.cv["summary"] == "Cloud DevOps Engineer | Kubernetes, Docker, Prometheus"
    )
    assert inputs.job["stack"]
    assert inputs.cv["stack"]

    result = compute_match_score(inputs.job, inputs.cv, weights)
    tech = next(
        criterion for criterion in result.criteria if criterion.name == "Tecnologias"
    )

    assert tech.s_i != 0.5
    assert "3 encontrada(s)" in tech.detail
    assert "1 ausente(s)" in tech.detail
    assert {"Kubernetes", "Docker", "Prometheus"} <= set(result.matched_keywords)
    assert "Linux" in set(result.missing_keywords)


def test_cli_e2e_report_populates_stack_and_keywords(tmp_path: Path) -> None:
    job = tmp_path / "vaga.md"
    cv = tmp_path / "cv.txt"
    out = tmp_path / "relatorio.json"
    job.write_text(JOB_STACK_TEXT, encoding="utf-8")
    cv.write_text(CV_STACK_TEXT, encoding="utf-8")

    code, _stdout, stderr = _run_cli(
        "--resume",
        str(cv),
        "--job",
        str(job),
        "--weights",
        str(WEIGHTS_PATH),
        "--out",
        str(out),
        "--format",
        "json",
        "--lang",
        "pt",
    )

    assert code == 0, stderr
    data = json.loads(out.read_text(encoding="utf-8"))
    tech = next(
        criterion
        for criterion in data["job_match"]["criteria"]
        if criterion["name"] == "Tecnologias"
    )

    assert tech["score"] != 0.5
    assert "3 encontrada(s)" in tech["detail"]
    assert "1 ausente(s)" in tech["detail"]
    assert data["keywords"]["matched"]
    assert data["keywords"]["missing"]


def test_cargo_uses_curated_title_and_summary_not_full_text() -> None:
    weights = load_weights_config(WEIGHTS_PATH)
    inputs = build_match_inputs(
        {"text": JOB_FULL_TEXT},
        {"text": CV_FULL_TEXT},
        tech_weights=weights.technologies,
    )

    assert inputs.job["title"] == "DevOps Pleno"
    assert (
        inputs.cv["summary"] == "Cloud DevOps Engineer | Kubernetes, Docker, Prometheus"
    )
    assert inputs.job["title"] != JOB_FULL_TEXT
    assert inputs.cv["summary"] != CV_FULL_TEXT

    result = compute_match_score(inputs.job, inputs.cv, weights)
    cargo = next(
        criterion for criterion in result.criteria if criterion.name == "Cargo"
    )
    assert cargo.s_i > 0.0

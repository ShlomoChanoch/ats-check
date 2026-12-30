"""Testes de extração determinística de título/resumo/nível/stack."""

from __future__ import annotations

from src.job_cv_input import build_match_inputs

PT_JOB = """### 🎯 Cargo
DevOps Pleno
### 📊 Nível de Experiência
Pleno
### 🛠️ Stack/Tecnologias
- Kubernetes, Docker, Prometheus, Linux
"""

PT_CV = """JOÃO CARLOS DA SILVA
Cloud Engineer · OCI · Kubernetes · DevOps | Oracle ACE
São Paulo – Brasil (remoto) · +55 (11) 90000-0000 · email@example.com · LinkedIn · GitHub
RESUMO
Engenheiro de nuvem especializado em OCI, Kubernetes e DevOps.
COMPETÊNCIAS
Kubernetes, Docker, Prometheus, Linux, Terraform
"""

EN_JOB = """## Role
DevOps Engineer
## Seniority
Senior
## Stack/Tecnologias
- Kubernetes, Docker
"""

EN_CV = """Jane Doe
Senior Backend Engineer | Python, Django
Profile
Experienced backend engineer.
"""


def test_pt_fields_and_stack() -> None:
    result = build_match_inputs({"text": PT_JOB}, {"text": PT_CV}, {})

    assert result.job["title"] == "DevOps Pleno"
    assert result.job["nivel"] == "Pleno"
    assert {"Kubernetes", "Docker", "Prometheus", "Linux"} <= set(result.job["stack"])

    assert (
        result.cv["summary"]
        == "Cloud Engineer · OCI · Kubernetes · DevOps | Oracle ACE"
    )
    assert result.cv["nivel"] is None
    assert {
        "Kubernetes",
        "Docker",
        "Prometheus",
        "Linux",
        "Terraform",
    } <= set(result.cv["stack"])
    assert result.warnings == ()


def test_en_headers_and_level_mapping() -> None:
    result = build_match_inputs({"text": EN_JOB}, {"text": EN_CV}, {})

    assert result.job["title"] == "DevOps Engineer"
    assert result.job["nivel"] == "Sênior"
    assert {"Kubernetes", "Docker"} <= set(result.job["stack"])
    assert result.cv["summary"] == "Senior Backend Engineer | Python, Django"
    assert result.cv["nivel"] is None
    assert "Python" in result.cv["stack"]


def test_en_profile_header_without_headline() -> None:
    cv = "Jane Doe\nProfile\nExperienced backend engineer.\n"
    result = build_match_inputs({"text": EN_JOB}, {"text": cv}, {})

    assert result.cv["summary"] == "Experienced backend engineer."


def test_en_experience_level_mid() -> None:
    job = "## Role\nDevOps Engineer\n## Experience Level\nMid-level\n"
    result = build_match_inputs({"text": job}, {"text": EN_CV}, {})

    assert result.job["title"] == "DevOps Engineer"
    assert result.job["nivel"] == "Pleno"


def test_en_title_header_inline() -> None:
    job = "Title: DevOps Engineer\n"
    result = build_match_inputs({"text": job}, {"text": EN_CV}, {})

    assert result.job["title"] == "DevOps Engineer"


def test_no_level_inference() -> None:
    job = "### Cargo\nDevOps\n"
    cv = "Jane Doe\nSenior Engineer | Python\n"
    result = build_match_inputs({"text": job}, {"text": cv}, {})

    assert result.job["nivel"] is None
    assert result.cv["nivel"] is None


def test_fallbacks_use_first_line_or_paragraph_not_full_text() -> None:
    job = "DevOps Pleno\nResponsibilities include Kubernetes and Docker.\n"
    cv = "Jane Doe\nFirst paragraph line one.\nSecond line.\n\nExperiência\n..."
    result = build_match_inputs({"text": job}, {"text": cv}, {})

    assert result.job["title"] == "DevOps Pleno"
    assert result.job["title"] != job
    assert result.cv["summary"] != cv
    assert "First paragraph line one" in result.cv["summary"]

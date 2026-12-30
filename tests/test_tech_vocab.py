"""Testes do vocabulário base e do contrato de peso zero (US-1.1/F4.3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config_loader import load_weights_config
from src.matcher import compute_tech_score
from src.tech_vocab import extract_technologies


def test_java_not_matched_inside_javascript() -> None:
    assert extract_technologies("JavaScript") == ["JavaScript"]
    assert "Java" not in extract_technologies("JavaScript")


def test_symbol_terms_and_token_boundaries() -> None:
    text = "Uso CI/CD, C# e .NET; não é C++11 nem Node.jsx"
    found = extract_technologies(text)

    assert "CI/CD" in found
    assert "C#" in found
    assert ".NET" in found
    # C++11 e Node.jsx não devem gerar falso positivo de substring.
    assert "C++" not in found
    assert "Node.js" not in found


def test_fallback_vocab_with_empty_weights() -> None:
    job_text = "Kubernetes, Docker, Prometheus, Linux"
    cv_text = "Kubernetes, Docker, Prometheus, Terraform"

    job_techs = extract_technologies(job_text, {})
    cv_techs = extract_technologies(cv_text, {})

    assert set(job_techs) == {"Kubernetes", "Docker", "Prometheus", "Linux"}
    assert set(cv_techs) == {"Kubernetes", "Docker", "Prometheus", "Terraform"}

    result = compute_tech_score(job_techs, cv_techs, {})
    assert not result.neutral
    assert result.s_tech == pytest.approx(0.75)
    assert {match.tech for match in result.found} == {
        "Kubernetes",
        "Docker",
        "Prometheus",
    }
    assert {match.tech for match in result.missing} == {"Linux"}


def test_custom_weights_add_tech_not_in_base_vocab() -> None:
    assert extract_technologies("Uso CustomTool", {"CustomTool": 3}) == ["CustomTool"]

    result = compute_tech_score(["CustomTool"], ["Other"], {"CustomTool": 3})
    assert not result.neutral
    assert {match.tech for match in result.missing} == {"CustomTool"}


def test_weight_zero_in_yaml_removes_base_tech_from_both_sides(
    tmp_path: Path,
) -> None:
    weights_path = tmp_path / "weights.yaml"
    weights_path.write_text(
        """
version: 1
criteria:
  Tecnologias: 30
  Cargo: 25
  Nível: 20
  Modalidade: 10
  Localização: 10
  Salário: 5
technologies:
  Docker: 0
  Kubernetes: 5
default_tech_weight: 1
""",
        encoding="utf-8",
    )
    config = load_weights_config(weights_path)

    job_techs = extract_technologies("Kubernetes e Docker", config.technologies)
    cv_techs = extract_technologies("Kubernetes e Docker", config.technologies)

    assert "Docker" in job_techs
    assert "Docker" in cv_techs

    result = compute_tech_score(job_techs, cv_techs, config)

    assert "Docker" in {match.tech for match in result.excluded}
    assert "Docker" not in {match.tech for match in result.found}
    assert "Docker" not in {match.tech for match in result.missing}
    assert result.s_tech == pytest.approx(1.0)


def test_linux_distribution_aliases_map_to_linux() -> None:
    found = extract_technologies(
        "RHEL, Oracle Linux, CentOS Stream, Fedora, Arch Linux, SUSE, openSUSE"
    )

    assert found == ["Linux"]


def test_red_hat_openshift_is_not_linux() -> None:
    found = extract_technologies("Red Hat OpenShift on OCI")

    assert "OpenShift" in found
    assert "Linux" not in found
    assert "OCI" in found


def test_cloud_full_names_map_to_providers() -> None:
    found = extract_technologies(
        "Oracle Cloud Infrastructure, Amazon Web Services, "
        "Google Cloud Platform, Microsoft Azure"
    )

    assert found == ["OCI", "AWS", "GCP", "Azure"]


def test_new_tools_are_separate_canonicals() -> None:
    found = extract_technologies(
        "Podman, Docker, Helm, Kubernetes, OpenTelemetry, Prometheus, "
        "Terraform, OpenTofu, Argo CD, Grafana"
    )

    assert set(found) == {
        "Podman",
        "Docker",
        "Helm",
        "Kubernetes",
        "OpenTelemetry",
        "Prometheus",
        "Terraform",
        "OpenTofu",
        "ArgoCD",
        "Grafana",
    }
    assert "Podman" in found and "Docker" in found
    assert "OpenTofu" in found and "Terraform" in found
    assert "Helm" in found and "Kubernetes" in found
    assert "OpenTelemetry" in found and "Prometheus" in found


def test_new_aliases_preserve_token_boundaries() -> None:
    found = extract_technologies("RHEL-based CentOS Stream Fedora-like SUSE Linux")

    assert found == ["Linux"]
    assert extract_technologies("SUSEd") == []
    assert extract_technologies("helmholtz") == []


def test_otel_alias_does_not_match_hotel() -> None:
    assert "OpenTelemetry" not in extract_technologies("hotel")


def test_weight_zero_with_new_alias(tmp_path: Path) -> None:
    weights_path = tmp_path / "weights.yaml"
    weights_path.write_text(
        """
version: 1
criteria:
  Tecnologias: 30
  Cargo: 25
  Nível: 20
  Modalidade: 10
  Localização: 10
  Salário: 5
technologies:
  Linux: 0
  Kubernetes: 1
default_tech_weight: 1
""",
        encoding="utf-8",
    )
    config = load_weights_config(weights_path)

    job_techs = extract_technologies("RHEL e Kubernetes", config.technologies)
    cv_techs = extract_technologies("RHEL e Kubernetes", config.technologies)

    assert "Linux" in job_techs
    assert "Kubernetes" in job_techs

    result = compute_tech_score(job_techs, cv_techs, config)

    assert "Linux" in {match.tech for match in result.excluded}
    assert "Linux" not in {match.tech for match in result.found}
    assert "Linux" not in {match.tech for match in result.missing}
    assert result.s_tech == pytest.approx(1.0)

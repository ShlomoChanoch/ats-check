"""Testes da régua determinística do critério Cargo."""

from __future__ import annotations

from src.cargo_match import evaluate_cargo, strip_seniority
from src.matcher import compute_match_score

WEIGHTS = {
    "criteria": {
        "Tecnologias": 40,
        "Cargo": 25,
        "Nível": 20,
        "Modalidade": 10,
        "Localização": 10,
        "Salário": 5,
    },
    "technologies": {},
    "default_tech_weight": 1,
}


def test_match_direct_devops() -> None:
    result = evaluate_cargo("DevOps Pleno", "DevOps Engineer")

    assert result.score == 1.0
    assert "match direto" in result.detail


def test_match_direct_cloud_role() -> None:
    result = evaluate_cargo("Cloud Engineer", "Cloud Engineer")

    assert result.score == 1.0
    assert "match direto" in result.detail


def test_same_family_infra_ops_platform_vs_sre() -> None:
    result = evaluate_cargo("Platform Engineer", "SRE")

    assert result.score == 0.9
    assert "mesma família" in result.detail


def test_same_family_infra_ops_devsecops_vs_devops() -> None:
    result = evaluate_cargo("DevSecOps", "DevOps")

    assert result.score == 0.9
    assert "mesma família" in result.detail


def test_related_cloud_infra_ops() -> None:
    result = evaluate_cargo("Cloud Engineer", "DevOps")

    assert result.score == 0.7
    assert "famílias relacionadas" in result.detail


def test_different_areas_marketing_data() -> None:
    result = evaluate_cargo("Marketing Executive", "Data Analyst Python")

    assert result.score == 0.0
    assert "áreas distintas" in result.detail


def test_different_areas_qa_devops() -> None:
    result = evaluate_cargo("QA Engineer", "DevOps")

    assert result.score == 0.0
    assert "áreas distintas" in result.detail


def test_different_areas_backend_frontend() -> None:
    result = evaluate_cargo("Backend Developer", "Frontend Developer")

    assert result.score == 0.0
    assert "áreas distintas" in result.detail


def test_seniority_removed_before_cargo_comparison() -> None:
    result = evaluate_cargo("DevOps Pleno", "Senior DevOps Engineer")

    assert result.score == 1.0
    assert "match direto" in result.detail


def test_seniority_staff_and_principal_removed() -> None:
    result = evaluate_cargo("Staff DevOps Engineer", "Principal DevOps")

    assert result.score == 1.0
    assert "match direto" in result.detail


def test_seniority_only_terms_has_no_role() -> None:
    result = evaluate_cargo("Pleno", "Sênior")

    assert result.score == 0.0
    assert "sem termo de cargo" in result.detail


def test_lead_not_removed_irrestrito() -> None:
    assert strip_seniority("Tech Lead DevOps") == "tech lead devops"
    assert strip_seniority("Staff DevOps") == "devops"
    assert strip_seniority("Principal DevOps") == "devops"


def test_other_seniority_terms_removed() -> None:
    assert strip_seniority("Mid-level Backend Engineer") == "backend engineer"
    assert strip_seniority("Intern DevOps") == "devops"
    assert strip_seniority("Estágio Backend") == "backend"


def test_cloud_provider_isolation_is_not_cloud() -> None:
    result = evaluate_cargo("Backend Developer AWS", "Cloud Engineer")

    assert result.score == 0.0
    assert "áreas distintas" in result.detail


def test_cloud_provider_with_role_is_cloud() -> None:
    result = evaluate_cargo("Cloud Engineer AWS", "Cloud Engineer")

    assert result.score == 1.0
    assert "match direto" in result.detail


def test_cloud_role_terms() -> None:
    assert evaluate_cargo("CloudOps", "DevOps").score == 0.7
    assert evaluate_cargo("Engenheiro Cloud", "DevOps").score == 0.7
    assert evaluate_cargo("Arquiteto Cloud", "Platform Engineer").score == 0.7


def test_fallback_for_unknown_roles() -> None:
    result = evaluate_cargo("Aerospace Systems Engineer", "Aerospace Systems Architect")

    assert result.score > 0.0
    assert "fallback TF-IDF" in result.detail


def test_deterministic() -> None:
    first = evaluate_cargo("DevOps Pleno", "Senior DevOps Engineer")
    second = evaluate_cargo("DevOps Pleno", "Senior DevOps Engineer")

    assert (first.score, first.detail) == (second.score, second.detail)


def test_compute_match_score_uses_rubric() -> None:
    job = {"title": "DevOps Pleno", "stack": []}
    cv = {"summary": "Senior DevOps Engineer", "stack": []}

    result = compute_match_score(job, cv, WEIGHTS)
    cargo = next(item for item in result.criteria if item.name == "Cargo")

    assert cargo.s_i == 1.0
    assert "match direto" in cargo.detail

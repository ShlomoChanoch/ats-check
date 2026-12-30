from __future__ import annotations

import pytest

from src.config_loader import WeightsConfig
from src.match_metadata import CandidateProfile, JobMeta
from src.matcher import compute_match_score

CRITERIA: dict[str, float] = {
    "Tecnologias": 30,
    "Cargo": 25,
    "Nível": 20,
    "Modalidade": 10,
    "Localização": 10,
    "Salário": 5,
}


def make_weights() -> WeightsConfig:
    return WeightsConfig(
        criteria=CRITERIA,
        technologies={"Python": 5},
        default_tech_weight=1,
    )


def job(**overrides) -> dict:
    data = {
        "title": "Engenheiro DevOps",
        "stack": ["Python"],
        "seniority": "Sênior",
        "modality": "presencial",
        "location": "Europa",
        "salary_floor": 7000,
    }
    data.update(overrides)
    return data


def cv(**overrides) -> dict:
    data = {
        "summary": "Engenheiro DevOps",
        "stack": ["Python"],
        "seniority": "Júnior",
        "modality": "presencial",
        "location": "Europa",
        "salary_expectation": 12000,
    }
    data.update(overrides)
    return data


def by_name(result) -> dict[str, object]:
    return {item.name: item for item in result.criteria}


def test_nivel_usa_o_melhor_nivel_do_candidato() -> None:
    result = compute_match_score(
        job(),
        cv(),
        make_weights(),
        job_meta=JobMeta(nivel="Sênior"),
        candidate=CandidateProfile(niveis=("Pleno", "Sênior")),
    )

    assert by_name(result)["Nível"].s_i == pytest.approx(1.0)


def test_nivel_lista_avulsa_nao_e_tratada_como_match_exato() -> None:
    result = compute_match_score(
        job(),
        cv(),
        make_weights(),
        job_meta=JobMeta(nivel="Sênior"),
        candidate=CandidateProfile(niveis=("Júnior", "Pleno")),
    )

    assert by_name(result)["Nível"].s_i == pytest.approx(0.5)


def test_modalidade_usa_o_candidato_e_nao_o_texto_do_curriculo() -> None:
    result = compute_match_score(
        job(),
        cv(),
        make_weights(),
        job_meta=JobMeta(modalidade="remoto"),
        candidate=CandidateProfile(modalidades=("hibrido", "remoto")),
    )

    assert by_name(result)["Modalidade"].s_i == pytest.approx(1.0)


def test_modalidade_diferente_e_zero() -> None:
    result = compute_match_score(
        job(),
        cv(),
        make_weights(),
        job_meta=JobMeta(modalidade="presencial"),
        candidate=CandidateProfile(modalidades=("hibrido", "remoto")),
    )

    assert by_name(result)["Modalidade"].s_i == pytest.approx(0.0)


def test_localizacao_e_direcional_vaga_cobre_candidato() -> None:
    result = compute_match_score(
        job(),
        cv(),
        make_weights(),
        job_meta=JobMeta(localizacao=("brasil",)),
        candidate=CandidateProfile(localizacoes=("sao_paulo_sp",)),
    )

    assert by_name(result)["Localização"].s_i == pytest.approx(1.0)


def test_localizacao_nao_abre_brecha_para_candidato_mais_amplo() -> None:
    result = compute_match_score(
        job(),
        cv(),
        make_weights(),
        job_meta=JobMeta(localizacao=("sao_paulo_sp",)),
        candidate=CandidateProfile(localizacoes=("brasil",)),
    )

    assert by_name(result)["Localização"].s_i == pytest.approx(0.0)


def test_salario_usa_piso_da_vaga_e_pretensao_do_candidato() -> None:
    result = compute_match_score(
        job(),
        cv(),
        make_weights(),
        job_meta=JobMeta(salario_minimo=10000),
        candidate=CandidateProfile(salario_minimo=8000),
    )

    assert by_name(result)["Salário"].s_i == pytest.approx(1.0)


def test_salario_piso_insuficiente_e_zero() -> None:
    result = compute_match_score(
        job(),
        cv(),
        make_weights(),
        job_meta=JobMeta(salario_minimo=7000),
        candidate=CandidateProfile(salario_minimo=8000),
    )

    assert by_name(result)["Salário"].s_i == pytest.approx(0.0)


def test_job_meta_sem_candidato_mantém_modalidade_inativa() -> None:
    result = compute_match_score(
        job(modality=None, location=None, salary_floor=None),
        cv(modality=None, location=None, salary_expectation=None),
        make_weights(),
        job_meta=JobMeta(modalidade="remoto"),
    )

    assert by_name(result)["Modalidade"].s_i is None
    assert "Modalidade" in result.redistributed_criteria


def test_job_meta_only_ativa_nivel_e_deixa_outros_inativos() -> None:
    result = compute_match_score(
        job(
            seniority="Sênior",
            modality=None,
            location=None,
            salary_floor=None,
        ),
        cv(
            seniority="Sênior",
            modality=None,
            location=None,
            salary_expectation=None,
        ),
        make_weights(),
        job_meta=JobMeta(nivel="Sênior"),
    )

    assert by_name(result)["Nível"].s_i == pytest.approx(1.0)
    assert by_name(result)["Modalidade"].s_i is None
    assert by_name(result)["Localização"].s_i is None
    assert by_name(result)["Salário"].s_i is None


def test_candidate_only_ativa_nivel_e_deixa_outros_inativos() -> None:
    result = compute_match_score(
        job(
            seniority="Sênior",
            modality=None,
            location=None,
            salary_floor=None,
        ),
        cv(
            seniority="Sênior",
            modality=None,
            location=None,
            salary_expectation=None,
        ),
        make_weights(),
        candidate=CandidateProfile(
            niveis=("Pleno", "Sênior"),
            modalidades=("remoto",),
            localizacoes=("brasil",),
            salario_minimo=8000,
        ),
    )

    assert by_name(result)["Nível"].s_i == pytest.approx(1.0)
    assert by_name(result)["Modalidade"].s_i is None
    assert by_name(result)["Localização"].s_i is None
    assert by_name(result)["Salário"].s_i is None


def test_salario_texto_9000_nao_vira_9_no_criterio() -> None:
    result = compute_match_score(
        job(salary_floor="9.000"),
        cv(salary_expectation="8.500"),
        make_weights(),
    )

    assert by_name(result)["Salário"].s_i == pytest.approx(1.0)

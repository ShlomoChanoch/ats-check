from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.match_metadata import (
    load_job_meta,
    location_score,
    parse_candidate,
    parse_salary_amount,
)


def _write_job(tmp_path: Path, payload: object) -> Path:
    path = tmp_path / "job.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_job_meta_null_is_absent_and_values_are_normalized(tmp_path: Path) -> None:
    path = _write_job(
        tmp_path,
        {
            "nivel": "Sênior / Liderança",
            "modalidade": "Híbrido (2x por semana)",
            "localizacao": "São Paulo/SP",
            "salario_minimo": None,
        },
    )

    meta = load_job_meta(path)

    assert meta.nivel == "Sênior"
    assert meta.modalidade == "hibrido"
    assert meta.localizacao == ("sao_paulo_sp",)
    assert meta.salario_minimo is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Híbrido 3x2", "hibrido"),
        ("Híbrido (2x por semana)", "hibrido"),
        ("Hybrid", "hibrido"),
        ("Home office", "remoto"),
        ("homeoffice", "remoto"),
        ("Remoto - Brasil", "remoto"),
        ("Presencial", "presencial"),
        ("On-site", "presencial"),
        ("onsite", "presencial"),
    ],
)
def test_modalidade_por_palavra_chave(tmp_path: Path, text: str, expected: str) -> None:
    path = _write_job(tmp_path, {"modalidade": text})

    assert load_job_meta(path).modalidade == expected


def test_localizacao_multi_valor_e_divisao_por_virgula_e_ponto_e_virgula(
    tmp_path: Path,
) -> None:
    path = _write_job(tmp_path, {"localizacao": "EMEA, LATAM; Canada, USA"})

    assert load_job_meta(path).localizacao == (
        "emea",
        "latam",
        "canada",
        "usa",
    )


def test_localizacao_direcional_vaga_cobre_candidato() -> None:
    assert location_score(("brasil",), ("sao_paulo_sp",)) == 1.0
    assert location_score(("latam",), ("brasil",)) == 1.0
    assert location_score(("worldwide",), ("latam",)) == 1.0
    assert location_score(("sao_paulo_sp",), ("sao_paulo_sp",)) == 1.0


def test_localizacao_nao_perdoa_candidato_mais_amplo() -> None:
    assert location_score(("sao_paulo_sp",), ("brasil",)) == 0.0
    assert location_score(("brasil",), ("latam",)) == 0.0
    assert location_score(("latam",), ("worldwide",)) == 0.0


def test_localizacao_multi_valor_da_view_e_direcional() -> None:
    job = ("emea", "latam", "canada", "usa")
    assert location_score(job, ("brasil",)) == 1.0
    assert location_score(("bulgaria", "hungary"), ("brasil",)) == 0.0


def test_localizacao_inativa_quando_falta_lado() -> None:
    assert location_score((), ("brasil",)) is None
    assert location_score(("brasil",), ()) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("8000", 8000),
        ("8.000", 8000),
        ("8,000", 8000),
        ("R$ 8.000", 8000),
        ("BRL 8.000", 8000),
        ("8.000,50", 8000.5),
        ("8,50", 8.5),
        ("8.5", 8.5),
        ("1.234.567", 1234567),
        ("1,234,567", 1234567),
        (8000, 8000),
        (8000.5, 8000.5),
        ("8k", None),
        ("8 mil", None),
        ("8.000 a 12.000", None),
        ("USD 8000", None),
        (True, None),
        (None, None),
    ],
)
def test_parser_de_salario_preserva_milhar(
    value: object, expected: float | None
) -> None:
    assert parse_salary_amount(value) == expected


def test_job_meta_rejeita_chave_desconhecida(tmp_path: Path) -> None:
    path = _write_job(tmp_path, {"nivel": "Sênior", "bonus": 100})

    with pytest.raises(ValueError, match="chaves desconhecidas"):
        load_job_meta(path)


def test_job_meta_rejeita_salario_string(tmp_path: Path) -> None:
    path = _write_job(tmp_path, {"salario_minimo": "8000"})

    with pytest.raises((TypeError, ValueError), match="salario_minimo"):
        load_job_meta(path)


def test_job_meta_rejeita_salario_zero_ou_negativo(tmp_path: Path) -> None:
    for value in (0, -1):
        path = _write_job(tmp_path, {"salario_minimo": value})
        with pytest.raises(ValueError, match="salario_minimo"):
            load_job_meta(path)


def test_job_meta_rejeita_localizacao_vazia(tmp_path: Path) -> None:
    path = _write_job(tmp_path, {"localizacao": []})

    with pytest.raises(ValueError, match="localizacao"):
        load_job_meta(path)


def test_job_meta_rejeita_localizacao_nao_string(tmp_path: Path) -> None:
    path = _write_job(tmp_path, {"localizacao": [123]})

    with pytest.raises((TypeError, ValueError), match="localizacao"):
        load_job_meta(path)


def test_job_meta_rejeita_json_nao_objeto(tmp_path: Path) -> None:
    path = _write_job(tmp_path, [])

    with pytest.raises((TypeError, ValueError), match="objeto JSON"):
        load_job_meta(path)


def test_parse_candidate_normaliza_e_rejeita_invalidos() -> None:
    candidate = parse_candidate(
        {
            "niveis": ["Pleno", "Sênior / Liderança"],
            "modalidades": ["Híbrido (2x por semana)", "Home office"],
            "localizacoes": ["São Paulo/SP", "Brasil", "EMEA, LATAM"],
            "salario_minimo": 8000,
        }
    )

    assert candidate.niveis == ("Pleno", "Sênior")
    assert candidate.modalidades == ("hibrido", "remoto")
    assert candidate.localizacoes == (
        "sao_paulo_sp",
        "brasil",
        "emea",
        "latam",
    )
    assert candidate.salario_minimo == 8000

    with pytest.raises(ValueError, match="niveis"):
        parse_candidate({"niveis": "Pleno"})
    with pytest.raises(ValueError, match="localizacoes"):
        parse_candidate({"localizacoes": []})
    with pytest.raises((TypeError, ValueError), match="salario_minimo"):
        parse_candidate({"salario_minimo": "8000"})
    with pytest.raises(ValueError, match="desconhecidas"):
        parse_candidate({"bonus": 1})


def test_load_job_meta_all_null_is_empty(tmp_path: Path) -> None:
    path = _write_job(
        tmp_path,
        {
            "nivel": None,
            "modalidade": None,
            "localizacao": None,
            "salario_minimo": None,
        },
    )

    meta = load_job_meta(path)

    assert meta.nivel is None
    assert meta.modalidade is None
    assert meta.localizacao == ()
    assert meta.salario_minimo is None


def test_load_job_meta_arquivo_inexistente(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="não encontrado"):
        load_job_meta(tmp_path / "nao-existe.json")


def test_load_job_meta_json_invalido(tmp_path: Path) -> None:
    path = tmp_path / "job.json"
    path.write_text("{não é json", encoding="utf-8")

    with pytest.raises(ValueError, match="JSON válido"):
        load_job_meta(path)


def test_parse_candidate_vazio_e_perfil_vazio() -> None:
    candidate = parse_candidate({})

    assert candidate.niveis == ()
    assert candidate.modalidades == ()
    assert candidate.localizacoes == ()
    assert candidate.salario_minimo is None

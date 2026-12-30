"""Suíte de testes unitários do motor matemático do score (F4.2–F4.4 / US-4.5).

Cobertura exigida pela história:

* normalização de pesos arbitrários (pesos crus -> efetivos somando 1.0);
* tecnologia com peso ``0`` (exclusiva e combinada, exclusão bilateral);
* vaga sem stack (neutro ``0.5``) e ausência de divisão por zero;
* senioridade em 0/1/2+ degraus;
* redistribuição automática dos pesos no modo puramente textual;
* limites ``0`` e ``100`` e coerência entre total e contribuições.

Os testes são rápidos, isolados, determinísticos e sem acesso à internet.
As asserções de tolerância usam ``pytest.approx`` explicitamente.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config_loader import WeightsConfig
from matcher import (
    CRITERIA_ORDER,
    SENIORITY_LEVELS,
    aggregate_weighted_breakdown,
    aggregate_weighted_score,
    compute_match_score,
    compute_tech_score,
    compute_tfidf_cosine,
    seniority_score,
)

EMPTY_STOPWORDS: set[str] = set()

DEFAULT_WEIGHTS: dict[str, float] = {
    "Tecnologias": 30,
    "Cargo": 25,
    "Nível": 20,
    "Modalidade": 10,
    "Localização": 10,
    "Salário": 5,
}

# Pesos crus que somam 200 (proporcionalmente equivalentes aos padrão).
ARBITRARY_WEIGHTS: dict[str, float] = {
    "Tecnologias": 60,
    "Cargo": 50,
    "Nível": 40,
    "Modalidade": 20,
    "Localização": 20,
    "Salário": 10,
}


def make_weights(**criteria_overrides: float) -> WeightsConfig:
    """Monta um ``WeightsConfig`` com a régua padrão (opcionalmente sobrescrita)."""
    criteria = {**DEFAULT_WEIGHTS, **criteria_overrides}
    return WeightsConfig(
        criteria=criteria,
        technologies={"Python": 5, "Docker": 3, "Kubernetes": 4, "SQL": 4},
        default_tech_weight=1,
    )


def pairs(breakdown) -> list[tuple[str, int]]:
    """Converte ``found``/``missing``/``excluded`` em listas de tuplas."""
    return [(match.tech, match.weight) for match in breakdown]


# ---------------------------------------------------------------------------
# F4.2 — Similaridade de cosseno TF-IDF (base do critério Cargo)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text_a", "text_b", "expected"),
    [
        ("engenheiro devops pleno", "engenheiro devops pleno", 1.0),
        (
            "python django flask postgres",
            "cobranca marketing recrutamento rh",
            0.0,
        ),
        (
            "engenheiro devops kubernetes terraform aws docker",
            "engenheiro devops com experiencia em infraestrutura cloud docker",
            None,  # entre 0 e 1, valor exato não é estável o suficiente
        ),
    ],
)
def test_tfidf_cosine_known_values(
    text_a: str, text_b: str, expected: float | None
) -> None:
    score = compute_tfidf_cosine(text_a, text_b, EMPTY_STOPWORDS)

    assert 0.0 <= score <= 1.0
    if expected is not None:
        assert score == pytest.approx(expected, abs=1e-12)


def test_tfidf_cosine_empty_and_whitespace_returns_zero() -> None:
    assert compute_tfidf_cosine("", "", EMPTY_STOPWORDS) == 0.0
    assert compute_tfidf_cosine("   ", "\n\t", EMPTY_STOPWORDS) == 0.0
    assert compute_tfidf_cosine("", "engenheiro devops", EMPTY_STOPWORDS) == 0.0
    assert compute_tfidf_cosine("engenheiro devops", "", EMPTY_STOPWORDS) == 0.0


def test_tfidf_cosine_only_stopwords_returns_zero_without_raising() -> None:
    stopwords = {"para", "com", "o", "de", "em"}

    assert compute_tfidf_cosine("para com o", "de em com", stopwords) == 0.0
    assert compute_tfidf_cosine("PARA", "engenheiro devops", {"Para"}) == 0.0


def test_tfidf_cosine_bounds_over_various_pairs() -> None:
    pairs_to_check = [
        (
            "engenheiro devops kubernetes terraform aws docker",
            "outro texto totalmente diferente",
        ),
        ("python", "python"),
        ("a b c d e", "e d c b a"),
        ("", "texto qualquer"),
        ("texto qualquer", ""),
    ]
    for text_a, text_b in pairs_to_check:
        score = compute_tfidf_cosine(text_a, text_b, EMPTY_STOPWORDS)
        assert 0.0 <= score <= 1.0, (text_a, text_b, score)


def test_tfidf_cosine_is_fast() -> None:
    text_a = "engenheiro devops kubernetes terraform aws docker ci cd"
    text_b = "engenheiro devops com experiencia em infraestrutura cloud"
    start = time.perf_counter()
    for _ in range(20):
        compute_tfidf_cosine(text_a, text_b, EMPTY_STOPWORDS)
    elapsed = (time.perf_counter() - start) / 20

    assert elapsed < 0.5, f"cálculo lento: {elapsed:.3f}s"


# ---------------------------------------------------------------------------
# F4.3 — Pontuação ponderada de stack (0 a 1): peso 0, vaga sem stack, defaults
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("job_techs", "cv_techs", "weights", "default_weight", "expected", "neutral"),
    [
        # Pesos 1-5 comuns: 5 / (5 + 3).
        (["Python", "Docker"], ["Python"], {"Python": 5, "Docker": 3}, 1, 0.625, False),
        # Peso 0 combinada: PHP sai dos dois lados; a vaga vale 1.0 por Python.
        (["PHP", "Python"], ["Python"], {"PHP": 0, "Python": 4}, 1, 1.0, False),
        # Peso 0 exclusiva: denominador efetivo zero -> neutro exato 0.5.
        (["PHP"], ["PHP"], {"PHP": 0}, 1, 0.5, True),
        # Todas as techs com peso 0 -> neutro, sem divisão por zero.
        (
            ["Python", "Docker"],
            ["Python", "Docker"],
            {"Python": 0, "Docker": 0},
            1,
            0.5,
            True,
        ),
        # Vaga sem stack (None / lista vazia) -> neutro 0.5.
        (None, ["Python"], {"Python": 5}, 1, 0.5, True),
        ([], ["Python"], {"Python": 5}, 1, 0.5, True),
        # Nada encontrado -> 0.0 (não é neutro).
        (["Python"], ["Docker"], {"Python": 5, "Docker": 3}, 1, 0.0, False),
        # Peso 0 com tech ausente do CV também é neutralizada.
        (["Python", "Go"], ["Python"], {"Python": 4, "Go": 0}, 1, 1.0, False),
    ],
)
def test_compute_tech_score_parametrized(
    job_techs,
    cv_techs,
    weights,
    default_weight,
    expected,
    neutral,
) -> None:
    result = compute_tech_score(
        job_techs, cv_techs, weights, default_weight=default_weight
    )

    assert result.s_tech == pytest.approx(expected, abs=1e-12)
    assert result.neutral is neutral
    assert 0.0 <= result.s_tech <= 1.0


def test_compute_tech_score_zero_weight_exclusive_is_excluded_bilateral() -> None:
    """PHP peso 0 presente no CV não deve contribuir nem penalizar."""
    result = compute_tech_score(
        ["PHP", "Python"], ["Python", "PHP"], {"PHP": 0, "Python": 4}
    )

    assert result.s_tech == pytest.approx(1.0, abs=1e-12)
    assert pairs(result.found) == [("Python", 4)]
    assert pairs(result.missing) == []
    assert pairs(result.excluded) == [("PHP", 0)]


def test_compute_tech_score_zero_weight_combined_absent_from_cv() -> None:
    """PHP peso 0 ausente do CV: sai do numerador e do denominador."""
    result = compute_tech_score(["PHP", "Python"], ["Python"], {"PHP": 0, "Python": 4})

    assert result.s_tech == pytest.approx(1.0, abs=1e-12)
    assert pairs(result.found) == [("Python", 4)]
    assert pairs(result.missing) == []
    assert pairs(result.excluded) == [("PHP", 0)]


def test_compute_tech_score_job_without_stack_is_exactly_neutral() -> None:
    for job_techs in (None, [], ""):
        result = compute_tech_score(job_techs, ["Python"], {"Python": 5})
        assert result.s_tech == pytest.approx(0.5, abs=1e-12)
        assert result.neutral is True
        assert result.found == []
        assert result.missing == []


def test_compute_tech_score_missing_ordered_by_weight_descending() -> None:
    result = compute_tech_score(["A", "B", "C"], ["A"], {"A": 1, "B": 5, "C": 3})

    assert result.s_tech == pytest.approx(1 / 9, abs=1e-12)
    assert pairs(result.found) == [("A", 1)]
    assert pairs(result.missing) == [("B", 5), ("C", 3)]


def test_compute_tech_score_default_weight_for_unlisted_technology() -> None:
    result = compute_tech_score(
        ["Python", "Go"], ["Python"], {"Python": 5}, default_weight=2
    )

    assert result.s_tech == pytest.approx(5 / 7, abs=1e-12)
    assert pairs(result.missing) == [("Go", 2)]


def test_compute_tech_score_default_weight_zero_excludes_unlisted() -> None:
    result = compute_tech_score(
        ["Python", "Go"], ["Python", "Go"], {"Python": 5}, default_weight=0
    )

    assert result.s_tech == pytest.approx(1.0, abs=1e-12)
    assert pairs(result.found) == [("Python", 5)]
    assert pairs(result.excluded) == [("Go", 0)]


def test_compute_tech_score_case_insensitive_and_deduplicated() -> None:
    result = compute_tech_score(
        ["python", "DOCKER", "python"],
        ["PYTHON"],
        {"Python": 5, "Docker": 3},
    )

    # 5 / (5 + 3); a repetição "python" conta uma única vez.
    assert result.s_tech == pytest.approx(5 / 8, abs=1e-12)
    assert len(result.found) == 1
    assert pairs(result.found) == [("python", 5)]
    assert pairs(result.missing) == [("DOCKER", 3)]


def test_compute_tech_score_is_bounded() -> None:
    cases = [
        (["Python"], ["Python"], {"Python": 5}, 1),
        (["Python"], ["Docker"], {"Python": 5, "Docker": 3}, 1),
        (["A", "B", "C"], ["A", "B"], {"A": 1, "B": 5, "C": 3}, 1),
        (["A"], ["A", "B"], {"A": 0, "B": 5}, 1),
    ]
    for job_techs, cv_techs, weights, default_weight in cases:
        result = compute_tech_score(
            job_techs, cv_techs, weights, default_weight=default_weight
        )
        assert 0.0 <= result.s_tech <= 1.0


def test_compute_tech_score_invalid_weight_raises() -> None:
    with pytest.raises(ValueError):
        compute_tech_score(["Python"], ["Python"], {"Python": 6})
    with pytest.raises(ValueError):
        compute_tech_score(["Python"], ["Python"], {"Python": -1})
    with pytest.raises(ValueError):
        compute_tech_score(["Python"], ["Python"], {"Python": 2.5})


# ---------------------------------------------------------------------------
# Senioridade (F4.4): 0 / 1 / 2+ degraus
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("job_level", "cv_level", "expected"),
    [
        ("Pleno", "Pleno", 1.0),
        ("Júnior", "Pleno", 0.5),
        ("Pleno", "Sênior", 0.5),
        ("Sênior", "Staff", 0.5),
        ("Estágio", "Júnior", 0.5),
        ("Estágio", "Pleno", 0.0),
        ("Júnior", "Staff", 0.0),
        ("Staff", "Estágio", 0.0),
        ("pleno", "PLENO", 1.0),
        ("Pleno", "pleno", 1.0),
        (None, "Pleno", 0.5),  # neutro: Nível permanece ativo
        ("", "Pleno", 0.5),
        ("Nível inválido", "Pleno", 0.5),
    ],
)
def test_seniority_score_steps(
    job_level: str | None, cv_level: str | None, expected: float
) -> None:
    assert seniority_score(job_level, cv_level) == pytest.approx(expected, abs=1e-12)


def test_seniority_scale_is_ordered() -> None:
    assert SENIORITY_LEVELS == ("Estágio", "Júnior", "Pleno", "Sênior", "Staff")


def test_seniority_one_step_is_half_not_zero() -> None:
    """A regra de DoD: 1 degrau = 0.5, não 0.0."""
    assert seniority_score("Pleno", "Sênior") == pytest.approx(0.5, abs=1e-12)
    assert seniority_score("Sênior", "Pleno") == pytest.approx(0.5, abs=1e-12)


def test_seniority_two_or_more_steps_is_zero() -> None:
    assert seniority_score("Estágio", "Staff") == pytest.approx(0.0, abs=1e-12)
    assert seniority_score("Staff", "Estágio") == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# Agregação ponderada: normalização, redistribuição e limites
# ---------------------------------------------------------------------------

FULL_SCORES: dict[str, float | None] = {
    "Tecnologias": 1.0,
    "Cargo": 0.5,
    "Nível": 0.5,
    "Modalidade": 1.0,
    "Localização": 0.0,
    "Salário": 1.0,
}


def test_aggregate_full_ruler_matches_manual_formula() -> None:
    # 0.30*1 + 0.25*0.5 + 0.20*0.5 + 0.10*1 + 0.10*0 + 0.05*1 = 0.675
    total = aggregate_weighted_score(FULL_SCORES, DEFAULT_WEIGHTS)

    assert total == 68  # round(67.5)
    assert total == pytest.approx(68, abs=0)


def test_aggregate_arbitrary_raw_weights_are_scale_invariant() -> None:
    """Pesos crus que somam 200 devem dar o mesmo score que os padrão (somam 100)."""
    assert sum(DEFAULT_WEIGHTS.values()) == 100
    assert sum(ARBITRARY_WEIGHTS.values()) == 200

    assert aggregate_weighted_score(FULL_SCORES, ARBITRARY_WEIGHTS) == 68
    assert aggregate_weighted_score(FULL_SCORES, DEFAULT_WEIGHTS) == 68


def test_aggregate_effective_weights_sum_to_one() -> None:
    breakdown = aggregate_weighted_breakdown(FULL_SCORES, DEFAULT_WEIGHTS)

    assert sum(breakdown.effective_weights.values()) == pytest.approx(1.0, abs=1e-12)
    assert breakdown.redistributed_criteria == ()
    assert breakdown.total_score == 68


def test_aggregate_textual_redistribution() -> None:
    """Sem Modalidade/Localização/Salário, os pesos se redistribuem entre 3 critérios."""
    scores = {
        "Tecnologias": 1.0,
        "Cargo": 1.0,
        "Nível": 0.5,
        "Modalidade": None,
        "Localização": None,
        "Salário": None,
    }
    breakdown = aggregate_weighted_breakdown(scores, DEFAULT_WEIGHTS)

    assert breakdown.redistributed_criteria == ("Modalidade", "Localização", "Salário")
    assert breakdown.effective_weights["Tecnologias"] == pytest.approx(30 / 75)
    assert breakdown.effective_weights["Cargo"] == pytest.approx(25 / 75)
    assert breakdown.effective_weights["Nível"] == pytest.approx(20 / 75)
    assert breakdown.effective_weights["Modalidade"] == 0.0
    assert sum(breakdown.effective_weights.values()) == pytest.approx(1.0, abs=1e-12)
    # 0.4*1 + 1/3*1 + 4/15*0.5 = 0.8666... -> 87
    assert breakdown.total_score == 87
    assert aggregate_weighted_score(scores, DEFAULT_WEIGHTS) == 87


def test_aggregate_contributions_sum_to_total() -> None:
    breakdown = aggregate_weighted_breakdown(FULL_SCORES, DEFAULT_WEIGHTS)

    contributions = [
        value for value in breakdown.contributions.values() if value is not None
    ]
    # As contribuições somam 67.5; o total é a soma arredondada (round).
    assert sum(contributions) == pytest.approx(67.5, abs=1e-9)
    assert breakdown.total_score == round(sum(contributions))


def test_aggregate_inactive_criteria_have_zero_effective_weight() -> None:
    breakdown = aggregate_weighted_breakdown(
        {
            "Tecnologias": 1.0,
            "Cargo": None,
            "Nível": None,
            "Modalidade": None,
            "Localização": None,
            "Salário": None,
        },
        DEFAULT_WEIGHTS,
    )

    assert breakdown.effective_weights["Tecnologias"] == pytest.approx(1.0)
    assert breakdown.effective_weights["Cargo"] == 0.0
    assert breakdown.contributions["Cargo"] is None
    assert breakdown.redistributed_criteria == (
        "Cargo",
        "Nível",
        "Modalidade",
        "Localização",
        "Salário",
    )


def test_aggregate_zero_total_weight_is_zero_not_error() -> None:
    zeros = {name: 0 for name in CRITERIA_ORDER}

    breakdown = aggregate_weighted_breakdown(FULL_SCORES, zeros)

    assert breakdown.total_score == 0
    assert all(weight == 0.0 for weight in breakdown.effective_weights.values())


def test_aggregate_all_inactive_is_zero() -> None:
    scores = {name: None for name in CRITERIA_ORDER}

    assert aggregate_weighted_score(scores, DEFAULT_WEIGHTS) == 0


def test_aggregate_bounds_0_and_100() -> None:
    assert (
        aggregate_weighted_score(
            {name: 1.0 for name in CRITERIA_ORDER}, DEFAULT_WEIGHTS
        )
        == 100
    )
    assert (
        aggregate_weighted_score(
            {name: 0.0 for name in CRITERIA_ORDER}, DEFAULT_WEIGHTS
        )
        == 0
    )


def test_aggregate_three_arbitrary_weights() -> None:
    """Pesos arbitrários que somam 3 devem ser renormalizados (1/3 cada)."""
    scores = {"Tecnologias": 1.0, "Cargo": 1.0, "Nível": 0.5}
    weights = {"Tecnologias": 1, "Cargo": 1, "Nível": 1}

    # 1/3*1 + 1/3*1 + 1/3*0.5 = 0.8333... -> 83
    assert aggregate_weighted_score(scores, weights) == 83

    breakdown = aggregate_weighted_breakdown(scores, weights)
    assert breakdown.effective_weights["Tecnologias"] == pytest.approx(1 / 3, abs=1e-12)
    assert breakdown.effective_weights["Cargo"] == pytest.approx(1 / 3, abs=1e-12)
    assert breakdown.effective_weights["Nível"] == pytest.approx(1 / 3, abs=1e-12)
    assert sum(breakdown.effective_weights.values()) == pytest.approx(1.0, abs=1e-12)
    assert breakdown.redistributed_criteria == ()
    assert breakdown.total_score == 83


def test_aggregate_clamps_out_of_range_scores() -> None:
    """Limite defensivo: notas fora de 0..1 não escapam de 0..100."""
    above = {name: 1.5 for name in CRITERIA_ORDER}
    below = {name: -0.5 for name in CRITERIA_ORDER}

    assert aggregate_weighted_score(above, DEFAULT_WEIGHTS) == 100
    assert aggregate_weighted_score(below, DEFAULT_WEIGHTS) == 0


def test_aggregate_negative_weight_raises() -> None:
    with pytest.raises(ValueError):
        aggregate_weighted_score(
            {"Tecnologias": 1.0, "Cargo": 1.0},
            {"Tecnologias": 10, "Cargo": -1},
        )


def test_aggregate_independent_of_key_order() -> None:
    reversed_scores = dict(reversed(list(FULL_SCORES.items())))
    reversed_weights = dict(reversed(list(DEFAULT_WEIGHTS.items())))

    assert aggregate_weighted_score(reversed_scores, reversed_weights) == 68


# ---------------------------------------------------------------------------
# F4.4 — Score final vaga x currículo
# ---------------------------------------------------------------------------


def full_job(**overrides) -> dict:
    job = {
        "title": "Engenheiro DevOps Pleno",
        "stack": ["Python", "Docker", "Kubernetes"],
        "seniority": "Pleno",
        "modality": "remoto",
        "location": "São Paulo",
        "salary_floor": 8000,
    }
    job.update(overrides)
    return job


def full_cv(**overrides) -> dict:
    cv = {
        "summary": "Engenheiro DevOps Pleno",
        "stack": ["Python", "Docker", "Kubernetes"],
        "seniority": "Sênior",
        "modality": "remoto",
        "location": "São Paulo",
        "salary_expectation": 12000,
    }
    cv.update(overrides)
    return cv


def test_compute_match_score_full_ruler_exact_total() -> None:
    result = compute_match_score(full_job(), full_cv(), make_weights())

    # Tech 1.0, Cargo 1.0, Nível 0.5, Modalidade 1.0, Localização 1.0, Salário 0.0
    # -> 0.30 + 0.25 + 0.10 + 0.10 + 0.10 + 0.00 = 0.85
    assert result.total_score == 85
    assert result.redistributed_criteria == ()
    assert result.notes == ()

    by_name = {item.name: item for item in result.criteria}
    assert by_name["Tecnologias"].s_i == pytest.approx(1.0, abs=1e-12)
    assert by_name["Cargo"].s_i == pytest.approx(1.0, abs=1e-12)
    assert by_name["Nível"].s_i == pytest.approx(0.5, abs=1e-12)
    assert by_name["Modalidade"].s_i == pytest.approx(1.0, abs=1e-12)
    assert by_name["Localização"].s_i == pytest.approx(1.0, abs=1e-12)
    assert by_name["Salário"].s_i == pytest.approx(0.0, abs=1e-12)

    assert by_name["Nível"].peso_original == pytest.approx(20)
    assert by_name["Nível"].peso_efetivo == pytest.approx(0.20, abs=1e-12)
    assert by_name["Nível"].contribuicao_pontos == pytest.approx(10.0, abs=1e-12)

    assert sum(
        item.contribuicao_pontos
        for item in result.criteria
        if item.contribuicao_pontos is not None
    ) == pytest.approx(85.0, abs=1e-9)


def test_compute_match_score_textual_redistribution() -> None:
    job = {"title": "Engenheiro DevOps", "stack": ["Python", "Docker"]}
    cv = {"summary": "Engenheiro DevOps", "stack": ["Python", "Docker"]}

    result = compute_match_score(job, cv, make_weights())

    assert result.total_score == 87  # 0.4*1 + 1/3*1 + 4/15*0.5
    assert result.redistributed_criteria == ("Modalidade", "Localização", "Salário")
    assert len(result.notes) == 3

    by_name = {item.name: item for item in result.criteria}
    assert by_name["Modalidade"].s_i is None
    assert by_name["Modalidade"].peso_efetivo == 0.0
    assert by_name["Modalidade"].contribuicao_pontos is None
    assert by_name["Tecnologias"].peso_efetivo == pytest.approx(0.4, abs=1e-12)
    assert by_name["Cargo"].peso_efetivo == pytest.approx(25 / 75, abs=1e-12)
    assert by_name["Nível"].peso_efetivo == pytest.approx(20 / 75, abs=1e-12)
    assert sum(item.peso_efetivo for item in result.criteria) == pytest.approx(
        1.0, abs=1e-12
    )

    # Consistência com a agregação direta das mesmas notas.
    scores = {name: item.s_i for name, item in by_name.items()}
    assert result.total_score == aggregate_weighted_score(scores, DEFAULT_WEIGHTS)


def test_compute_match_score_boundaries_100() -> None:
    job = full_job(
        seniority="Pleno",
        modality="remoto",
        location="São Paulo",
        salary_floor=10000,
    )
    cv = full_cv(
        seniority="Pleno",
        modality="remoto",
        location="São Paulo",
        salary_expectation=8000,
    )

    result = compute_match_score(job, cv, make_weights())

    assert result.total_score == 100
    assert all(item.s_i == pytest.approx(1.0, abs=1e-12) for item in result.criteria)


def test_compute_match_score_boundaries_0() -> None:
    job = full_job(
        title="Marketing Executive",
        stack=["Go"],
        seniority="Estágio",
        modality="remoto",
        location="Lisboa",
        salary_floor=1000,
    )
    cv = full_cv(
        summary="Data Analyst Python",
        stack=["Python"],
        seniority="Staff",
        modality="presencial",
        location="São Paulo",
        salary_expectation=9000,
    )

    result = compute_match_score(job, cv, make_weights())

    assert result.total_score == 0
    assert all(item.s_i == pytest.approx(0.0, abs=1e-12) for item in result.criteria)


def test_compute_match_score_uses_zero_weight_tech() -> None:
    """PHP peso 0 não pode penalizar a vaga quando está na régua."""
    job = full_job(stack=["PHP", "Python"])
    cv = full_cv(stack=["Python"])
    weights = WeightsConfig(
        criteria=dict(DEFAULT_WEIGHTS),
        technologies={"Python": 5, "Docker": 3, "Kubernetes": 4, "SQL": 4, "PHP": 0},
        default_tech_weight=1,
    )

    result = compute_match_score(job, cv, weights)

    assert result.total_score == 85  # igual ao caso sem PHP
    by_name = {item.name: item for item in result.criteria}
    assert by_name["Tecnologias"].s_i == pytest.approx(1.0, abs=1e-12)


def test_compute_match_score_job_without_stack_is_neutral() -> None:
    job = full_job(stack=[])
    cv = full_cv()

    result = compute_match_score(job, cv, make_weights())

    by_name = {item.name: item for item in result.criteria}
    assert by_name["Tecnologias"].s_i == pytest.approx(0.5, abs=1e-12)
    assert by_name["Tecnologias"].peso_efetivo == pytest.approx(0.30, abs=1e-12)


def test_compute_match_score_zero_weight_criterion_is_excluded() -> None:
    """Peso 0 em Nível remove o critério (não redistribui nem penaliza)."""
    weights = make_weights(Nível=0, Modalidade=0, Localização=0, Salário=0)
    result = compute_match_score(full_job(), full_cv(), weights)

    # Só Tecnologias (1.0) e Cargo (1.0) ficam ativos -> 100.
    assert result.total_score == 100
    by_name = {item.name: item for item in result.criteria}
    assert by_name["Nível"].peso_original == 0
    assert by_name["Nível"].peso_efetivo == 0.0
    assert by_name["Nível"].s_i == pytest.approx(0.5, abs=1e-12)
    assert "Nível" not in result.redistributed_criteria


def test_compute_match_score_accepts_mapping_config() -> None:
    from config_loader import load_weights_config

    config_path = Path(__file__).resolve().parents[1] / "config" / "weights.yaml"
    loaded = load_weights_config(config_path)

    via_object = compute_match_score(full_job(), full_cv(), loaded)
    via_mapping = compute_match_score(
        full_job(),
        full_cv(),
        {
            "criteria": dict(loaded.criteria),
            "technologies": dict(loaded.technologies),
            "default_tech_weight": loaded.default_tech_weight,
        },
    )

    assert via_mapping.total_score == via_object.total_score == 85


def test_compute_match_score_rejects_incomplete_ruler() -> None:
    with pytest.raises(ValueError):
        compute_match_score(full_job(), full_cv(), {"criteria": {"Tecnologias": 30}})


def test_compute_match_score_rejects_negative_weight() -> None:
    with pytest.raises(ValueError):
        compute_match_score(
            full_job(),
            full_cv(),
            {**DEFAULT_WEIGHTS, "Tecnologias": -1},
        )


def test_compute_match_score_is_deterministic() -> None:
    first = compute_match_score(full_job(), full_cv(), make_weights())
    second = compute_match_score(full_job(), full_cv(), make_weights())

    assert first.total_score == second.total_score
    assert [item.s_i for item in first.criteria] == [
        item.s_i for item in second.criteria
    ]
    assert first.redistributed_criteria == second.redistributed_criteria


def test_compute_match_score_result_has_six_criteria_in_order() -> None:
    result = compute_match_score(full_job(), full_cv(), make_weights())

    assert tuple(item.name for item in result.criteria) == CRITERIA_ORDER
    assert len(result.criteria) == 6


def test_compute_match_score_keywords_from_tech_diff() -> None:
    job = full_job(stack=["Python", "Docker", "Go"])
    cv = full_cv(stack=["Python", "Docker"])

    result = compute_match_score(job, cv, make_weights())

    assert "Go" in result.missing_keywords
    assert "Python" in result.matched_keywords
    assert "Docker" in result.matched_keywords


def test_compute_match_score_is_fast() -> None:
    start = time.perf_counter()
    for _ in range(20):
        compute_match_score(full_job(), full_cv(), make_weights())
    elapsed = time.perf_counter() - start

    assert elapsed < 2.0, f"suíte de score lenta: {elapsed:.3f}s para 20 chamadas"

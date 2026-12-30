from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from src.config_loader import ConfigSchemaError, load_weights_config


def _write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "weights.yaml"
    path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")
    return path


def test_load_weights_config_accepts_candidate_in_criteria_format(
    tmp_path: Path,
) -> None:
    path = _write(
        tmp_path,
        """
        version: 1
        criteria:
          Tecnologias: 30
          Cargo: 25
          Nível: 20
          Modalidade: 10
          Localização: 10
          Salário: 5
        candidate:
          niveis:
            - Pleno
            - Sênior
          modalidades:
            - Híbrido
            - Remoto
          localizacoes:
            - São Paulo/SP
            - Brasil
          salario_minimo: 8000
        """,
    )

    config = load_weights_config(path)

    assert config.candidate is not None
    assert config.candidate.niveis == ("Pleno", "Sênior")
    assert config.candidate.modalidades == ("hibrido", "remoto")
    assert config.candidate.localizacoes == ("sao_paulo_sp", "brasil")
    assert config.candidate.salario_minimo == 8000
    assert set(config.criteria) == {
        "Tecnologias",
        "Cargo",
        "Nível",
        "Modalidade",
        "Localização",
        "Salário",
    }


def test_flat_format_excludes_candidate_from_criteria(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        """
        version: 1
        Tecnologias: 60
        Cargo: 50
        Nível: 40
        Modalidade: 20
        Localização: 20
        Salário: 10
        technologies:
          Python: 5
        default_tech_weight: 3
        candidate:
          niveis:
            - Pleno
            - Sênior
          modalidades:
            - Híbrido
            - Remoto
          localizacoes:
            - São Paulo/SP
            - Brasil
          salario_minimo: 8000
        """,
    )

    config = load_weights_config(path)

    assert set(config.criteria) == {
        "Tecnologias",
        "Cargo",
        "Nível",
        "Modalidade",
        "Localização",
        "Salário",
    }
    assert config.candidate is not None
    assert config.candidate.niveis == ("Pleno", "Sênior")


@pytest.mark.parametrize(
    "candidate_block",
    [
        "candidate:\n          niveis: []\n",
        "candidate:\n          salario_minimo: '8000'\n",
        "candidate:\n          bonus: 1\n",
    ],
)
def test_load_weights_config_rejects_invalid_candidate(
    tmp_path: Path, candidate_block: str
) -> None:
    path = _write(
        tmp_path,
        f"""
        version: 1
        criteria:
          Tecnologias: 30
          Cargo: 25
          Nível: 20
          Modalidade: 10
          Localização: 10
          Salário: 5
        {candidate_block}
        """,
    )

    with pytest.raises(ConfigSchemaError, match="candidate"):
        load_weights_config(path)

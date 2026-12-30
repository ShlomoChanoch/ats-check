from __future__ import annotations

import json
from pathlib import Path

from src import cli


def _write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def _criteria(report: dict) -> dict[str, int | None]:
    return {item["name"]: item["score"] for item in report["job_match"]["criteria"]}


def test_cli_activates_nivel_modalidade_localizacao_salario_with_job_meta(
    tmp_path: Path,
    capsys,
) -> None:
    cv = _write(
        tmp_path,
        "cv.txt",
        "Currículo\n\nResumo\nEngenheiro DevOps Sênior\n\n"
        "Experiência\nDevOps\n\nHabilidades\nPython, Docker, Kubernetes\n",
    )
    job = _write(
        tmp_path,
        "job.md",
        "# DevOps Engineer\n\n"
        "Cargo: DevOps Engineer\n"
        "Nível: Sênior\n"
        "Modalidade: Híbrido\n"
        "Localização: São Paulo/SP\n"
        "Salário: 8.000\n"
        "Stack: Python, Docker, Kubernetes\n",
    )
    job_meta = _write(
        tmp_path,
        "job.json",
        json.dumps(
            {
                "nivel": "Sênior",
                "modalidade": "remoto",
                "localizacao": "Brasil",
                "salario_minimo": 10000,
            }
        ),
    )
    weights = _write(
        tmp_path,
        "weights.yaml",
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
    out = tmp_path / "report.json"

    code = cli.main(
        [
            "--resume",
            str(cv),
            "--job",
            str(job),
            "--weights",
            str(weights),
            "--job-meta",
            str(job_meta),
            "--out",
            str(out),
            "--format",
            "json",
        ]
    )

    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    scores = _criteria(report)
    assert scores["Nível"] == 100
    assert scores["Modalidade"] == 100
    assert scores["Localização"] == 100
    assert scores["Salário"] == 100


def test_cli_job_meta_null_salary_leaves_salary_inactive(
    tmp_path: Path,
    capsys,
) -> None:
    cv = _write(
        tmp_path,
        "cv.txt",
        "Currículo\n\nResumo\nEngenheiro DevOps Sênior\n\n"
        "Experiência\nDevOps\n\nHabilidades\nPython, Docker, Kubernetes\n",
    )
    job = _write(
        tmp_path,
        "job.md",
        "# DevOps Engineer\n\n"
        "Cargo: DevOps Engineer\n"
        "Nível: Sênior\n"
        "Modalidade: Híbrido\n"
        "Localização: São Paulo/SP\n"
        "Stack: Python, Docker, Kubernetes\n",
    )
    job_meta = _write(
        tmp_path,
        "job.json",
        json.dumps(
            {
                "nivel": "Sênior",
                "modalidade": "remoto",
                "localizacao": "Brasil",
                "salario_minimo": None,
            }
        ),
    )
    weights = _write(
        tmp_path,
        "weights.yaml",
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
    out = tmp_path / "report.json"

    code = cli.main(
        [
            "--resume",
            str(cv),
            "--job",
            str(job),
            "--weights",
            str(weights),
            "--job-meta",
            str(job_meta),
            "--out",
            str(out),
            "--format",
            "json",
        ]
    )

    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    scores = _criteria(report)
    assert scores["Nível"] == 100
    assert scores["Modalidade"] == 100
    assert scores["Localização"] == 100
    assert scores["Salário"] is None
    assert "Salário" in report["job_match"]["redistributed_criteria"]


def test_cli_rejects_unknown_job_meta_key(tmp_path: Path, capsys) -> None:
    cv = _write(
        tmp_path,
        "cv.txt",
        "Currículo\n\nResumo\nEngenheiro DevOps Sênior\n\n"
        "Experiência\nDevOps\n\nHabilidades\nPython, Docker, Kubernetes\n",
    )
    job = _write(
        tmp_path,
        "job.md",
        "# DevOps Engineer\n\nStack: Python, Docker, Kubernetes\n",
    )
    job_meta = _write(tmp_path, "job.json", json.dumps({"bonus": 1}))
    weights = _write(
        tmp_path,
        "weights.yaml",
        """
        version: 1
        criteria:
          Tecnologias: 30
          Cargo: 25
          Nível: 20
          Modalidade: 10
          Localização: 10
          Salário: 5
        """,
    )
    out = tmp_path / "report.json"

    code = cli.main(
        [
            "--resume",
            str(cv),
            "--job",
            str(job),
            "--weights",
            str(weights),
            "--job-meta",
            str(job_meta),
            "--out",
            str(out),
            "--format",
            "json",
        ]
    )

    assert code == 2
    assert "job-meta" in capsys.readouterr().err

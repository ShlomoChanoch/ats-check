"""CLI do ATS-Check: interface, validação de entradas e erros (US-1.3 / F1.3).

Contrato de saída:
  * erro de entrada/configuração -> ``stderr`` com prefixo ``Erro: `` e exit 2;
  * erro interno -> ``stderr`` com ``Erro interno:`` e exit 1;
  * sucesso -> relatório em ``stdout`` e exit 0.

Nenhum traceback é exibido por padrão; ``--debug`` habilita o detalhe técnico
de erros inesperados. A validação roda antes de qualquer leitura/processamento
(parser -> rules_engine), de modo que arquivos inexistentes, vazios, com
extensão não suportada ou PDFs protegidos nunca chegam ao motor de regras.

Com ``--dump-raw`` (F2.5 / US-2.5), a CLI imprime o ``raw_text`` exato, antes
de qualquer normalização, em um bloco delimitado e, quando ``--out`` é
informado, grava ``<nome_relatorio>.raw.txt`` ao lado do relatório em UTF-8.
A flag é opt-in: sem ela o terminal só recebe o relatório normal.
"""

from __future__ import annotations

import argparse
import math
import sys
import traceback
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.config_loader import (
    DEFAULT_PARSERS_PATH,
    DEFAULT_WEIGHTS_PATH,
    ConfigError,
    ParsersConfig,
    WeightsConfig,
    load_parsers_config,
    load_weights_config,
)
from src.exceptions import (
    AppError,
    EmptyFileError,
    InvalidConfigError,
    InvalidFileError,
    PermissionDeniedError,
    UnsupportedFormatError,
)
from src.job_cv_input import build_match_inputs
from src.match_metadata import load_job_meta
from src.validation import (
    quiet_parser_logs,
    validate_inputs,
    validate_weights_path,
)

if TYPE_CHECKING:  # pragma: no cover - só para tipagem
    from src.parser import ParsedDocument

__all__ = ["build_parser", "main", "run"]

PROG = "ats-check"
VERSION = "0.1.0"

EXIT_OK = 0
EXIT_INTERNAL_ERROR = 1
EXIT_USAGE_OR_INPUT = 2

_TEXT_SUFFIXES = (".txt", ".md")


def build_parser() -> argparse.ArgumentParser:
    """Constrói o parser de argumentos da CLI (ajuda e validação de flags)."""
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Audita um currículo (.pdf, .docx, .txt ou .md) contra uma vaga "
            "(.txt ou .md): valida as entradas e calcula um checklist de "
            "legibilidade ATS."
        ),
        epilog=(
            "Códigos de saída: 0 = sucesso; 1 = erro interno; "
            "2 = erro de entrada ou de configuração."
        ),
    )
    parser.add_argument(
        "--resume",
        required=True,
        metavar="CAMINHO",
        help="currículo a analisar (.pdf, .docx, .txt ou .md)",
    )
    parser.add_argument(
        "--job",
        required=True,
        metavar="CAMINHO",
        help="descrição da vaga (.txt ou .md)",
    )
    parser.add_argument(
        "--job-meta",
        default=None,
        metavar="CAMINHO",
        help=(
            "JSON opcional com metadados da vaga (nivel, modalidade, "
            "localizacao, salario_minimo). null é tratado como ausente."
        ),
    )
    parser.add_argument(
        "--weights",
        default=None,
        metavar="CAMINHO",
        help=(
            "arquivo YAML com a régua de pesos dos critérios e os pesos de "
            "tecnologia (padrão: config/weights.yaml ao lado do projeto). "
            "Os pesos dos critérios são normalizados para somar 1.0."
        ),
    )
    parser.add_argument(
        "--parsers",
        default=None,
        metavar="CAMINHO",
        help=(
            "arquivo YAML com os perfis de parser e as matrizes de regras "
            "(padrão: config/parsers.yaml ao lado do projeto)"
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{PROG} {VERSION}",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="mostra o traceback técnico de erros inesperados",
    )
    parser.add_argument(
        "--out",
        default=None,
        metavar="CAMINHO",
        help=(
            "caminho do relatório de saída; com --dump-raw, grava "
            "<nome_relatorio>.raw.txt ao lado dele em UTF-8"
        ),
    )
    parser.add_argument(
        "--format",
        choices=("md", "json"),
        default="md",
        metavar="FMT",
        help="formato do relatório gravado em --out: md (padrão) ou json",
    )
    parser.add_argument(
        "--dump-raw",
        action="store_true",
        help=(
            "exibe o texto cru extraído, antes de qualquer normalização, em "
            "bloco delimitado; com --out, grava <nome_relatorio>.raw.txt ao "
            "lado (padrão: desligado)"
        ),
    )
    parser.add_argument(
        "--lang",
        choices=("pt", "en"),
        default="pt",
        help="idioma do currículo para as regras bilíngues (padrão: pt)",
    )
    return parser


def _parser_module() -> Any:
    """Importa ``src.parser`` sob demanda (dependência opcional por formato)."""
    from src import parser as module

    return module


def _read_plain_text(path: Path, role: str) -> str:
    """Lê um arquivo de texto (.txt/.md) sem normalizar, rejeitando binário/vazio.

    O texto decodificado é devolvido exatamente como está (quebras de linha e
    espaços preservados) para que ``raw_text`` represente o conteúdo antes de
    qualquer limpeza (F2.5). A normalização é aplicada em
    ``ParsedDocument.normalized_text``, nunca em ``raw_text``.
    """
    try:
        data = path.read_bytes()
    except PermissionError as exc:
        raise PermissionDeniedError(
            f"sem permissão de leitura para o arquivo de {role} em {path}"
        ) from exc
    except OSError as exc:
        raise InvalidFileError(
            f"falha ao ler o arquivo de {role} em {path}: {exc.strerror or exc}"
        ) from exc

    if b"\x00" in data[:8192]:
        raise InvalidFileError(
            f"o arquivo de {role} parece binário em {path}; esperado texto "
            "(.txt ou .md)"
        )

    text: str | None = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise InvalidFileError(
            f"o arquivo de {role} em {path} tem codificação não suportada; "
            "esperado UTF-8 ou cp1252"
        )

    if not text.strip():
        raise EmptyFileError(
            f"o arquivo de {role} em {path} está vazio ou só contém espaços"
        )

    # Intencionalmente sem normalize_text(): raw_text precisa ficar cru.
    return text


def _extract_pdf(path: Path) -> ParsedDocument:
    """Extrai texto de um PDF já validado (delega para parser.extract_pdf, F2.1)."""
    parser = _parser_module()
    try:
        with quiet_parser_logs():
            return parser.extract_pdf(path)
    except AppError:
        raise
    except Exception as exc:  # pragma: no cover - defesa em profundidade
        raise InvalidFileError(
            f"não foi possível extrair texto do PDF em {path}: {exc}"
        ) from exc


def _extract_resume(path: Path) -> ParsedDocument:
    """Extrai o texto do currículo depois que a validação de entrada passou."""
    parser = _parser_module()
    suffix = path.suffix.lower()

    if suffix in _TEXT_SUFFIXES:
        text = _read_plain_text(path, "currículo")
        return parser.ParsedDocument(
            raw_text=text,
            normalized_text=parser.normalize_text(text),
            source_type=suffix.lstrip("."),
            metadata={},
        )

    if suffix == ".docx":
        try:
            document = parser.extract_docx(path)
        except AppError:
            raise
        except Exception as exc:  # pragma: no cover - defesa em profundidade
            raise InvalidFileError(
                f"não foi possível ler o currículo .docx em {path}: {exc}"
            ) from exc
        if not document.normalized_text.strip():
            raise EmptyFileError(
                f"o currículo em .docx em {path} não contém texto extraível "
                "(pode conter apenas imagens)"
            )
        return document

    if suffix == ".pdf":
        return _extract_pdf(path)

    # A validação já bloqueia, mas mantenha a fronteira explícita.
    raise UnsupportedFormatError(
        f'extensão não suportada "{suffix or "(sem extensão)"}" para o currículo; '
        f"formatos aceitos: .pdf, .docx, .txt, .md"
    )


def _load_job_text(path: Path) -> str:
    """Lê e limpa a descrição da vaga (usando a API ingestão de vagas)."""
    parser = _parser_module()
    try:
        return parser.load_job_description(path)
    except AppError:
        raise
    except OSError as exc:  # pragma: no cover - parse já normaliza OSError
        raise InvalidFileError(
            f"não foi possível ler a descrição da vaga em {path}: {exc.strerror or exc}"
        ) from exc


# Delimitadores do bloco de auditoria (F2.5). O conteúdo entre as linhas
# de conteúdo é o ``raw_text`` exato, sem normalização; as demais linhas são
# metadados e delimitadores, nunca parte do texto exibido.
_RAW_BLOCK_OPEN = "===== INÍCIO DO TEXTO CRU (--dump-raw) ====="
_RAW_BLOCK_CLOSE = "===== FIM DO TEXTO CRU (--dump-raw) ====="
_RAW_CONTENT_START = "----- INÍCIO DO TEXTO -----"
_RAW_CONTENT_END = "----- FIM DO TEXTO -----"


def _raw_dump_path(out_path: Path) -> Path:
    """Devolve ``<stem>.raw.txt`` ao lado do caminho de saída."""
    return out_path.with_name(f"{out_path.stem}.raw.txt")


def _print_raw_dump(resume: ParsedDocument, resume_path: Path) -> None:
    """Imprime o ``raw_text`` exato em um bloco delimitado (F2.5)."""
    print(_RAW_BLOCK_OPEN)
    print(f"Arquivo: {resume_path}")
    print(f"Fonte: {resume.source_type}")
    print(f"Caracteres: {len(resume.raw_text)}")

    pages = resume.metadata.get("page_count")
    if pages is not None:
        print(f"Páginas: {pages}")
    tables = resume.metadata.get("table_count")
    if tables is not None:
        print(f"Tabelas: {tables}")

    print(_RAW_CONTENT_START)
    sys.stdout.write(resume.raw_text)
    if not resume.raw_text.endswith("\n"):
        # Quebra de linha apenas para delimitar o bloco; o texto não muda.
        sys.stdout.write("\n")
    print(_RAW_CONTENT_END)
    print(_RAW_BLOCK_CLOSE)
    print(f"Texto exibido sem modificação ({len(resume.raw_text)} caracteres).")
    print()


def _write_raw_dump(raw_text: str, out_path: Path) -> Path:
    """Grava ``<stem>.raw.txt`` em UTF-8, sem normalizar e criando diretórios."""
    path = _raw_dump_path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw_text, encoding="utf-8", newline="\n")
    return path


def _dump_raw_text(
    resume: ParsedDocument,
    resume_path: Path,
    out_path: str | None,
) -> None:
    """Executa a auditoria de texto cru quando ``--dump-raw`` foi passado."""
    _print_raw_dump(resume, resume_path)

    if out_path is None:
        return

    candidate = Path(out_path)
    if candidate.is_dir():
        print(
            f"Aviso: --dump-raw não pôde gravar a auditoria: --out aponta para "
            f"um diretório ({candidate}); informe um caminho de arquivo.",
            file=sys.stderr,
        )
        return

    try:
        written = _write_raw_dump(resume.raw_text, candidate)
    except OSError as exc:
        print(
            f"Aviso: --dump-raw não pôde gravar {_raw_dump_path(candidate)} "
            f"({exc}); o texto cru continua acima.",
            file=sys.stderr,
        )
        return

    print(f"Arquivo de auditoria: {written}")


def _print_report(
    resume_path: Path,
    job_path: Path,
    resume: ParsedDocument,
    job_text: str,
    results: list[Any],
    overall_score: int | None = None,
    alerts: Sequence[str] = (),
) -> None:
    """Imprime o checklist de legibilidade em stdout (sucesso)."""
    print(f"{PROG} {VERSION} — validação e checklist de legibilidade")
    print(
        f"Currículo: {resume_path} "
        f"({len(resume.normalized_text)} caracteres, {resume.source_type})"
    )
    print(f"Vaga: {job_path} ({len(job_text.splitlines())} linhas)")
    print()
    if alerts:
        print("Alertas:")
        for alert in alerts:
            print(f"  - {alert}")
        print()
    print("Checklist de legibilidade (texto extraído):")
    for result in results:
        print(f"  [{result.status:<5}] {result.id}: {result.explanation}")

    measurable = [result for result in results if result.score is not None]
    print()
    if overall_score is not None:
        print(
            f"Nota de legibilidade (média das {len(measurable)} regra(s) "
            f"mensurável(is)): {overall_score}/100"
        )
    elif measurable:
        average = sum(result.score for result in measurable) / len(measurable)
        print(
            f"Nota de legibilidade (média das {len(measurable)} regra(s) "
            f"mensurável(is)): {average:.0f}/100"
        )
    else:
        print("Nenhuma regra mensurável por texto puro (n/d).")
    print(
        "Observação: a aderência à vaga (score 0-100) é calculada na etapa de matching."
    )


def _config_path(explicit: str | None, default: Path) -> Path:
    """Resolve o caminho de uma configuração (explícito ou padrão do projeto).

    Caminhos relativos são interpretados contra o diretório atual, como em
    qualquer CLI; o padrão é absoluto (ao lado de ``src/``) e não depende do
    diretório de execução.
    """
    return Path(explicit).expanduser() if explicit else default


def _load_configs(
    weights_path: Path, parsers_path: Path
) -> tuple[WeightsConfig, ParsersConfig]:
    """Lê e valida as duas configurações, traduzindo erros para a CLI.

    Levanta ``InvalidConfigError`` (exit 2) com a mensagem do loader, que já
    aponta arquivo, linha/chave e motivo.
    """
    try:
        weights = load_weights_config(weights_path)
        parsers = load_parsers_config(parsers_path)
    except ConfigError as exc:
        details = f"chave: {exc.key}" if getattr(exc, "key", None) else None
        raise InvalidConfigError(str(exc), details=details) from exc
    return weights, parsers


def _print_weights(weights: WeightsConfig) -> None:
    """Mostra a régua normalizada e a soma (prova da normalização)."""
    print("Régua de pesos (normalizada; a soma deve ser 1.0):")
    for name, weight in weights.criteria.items():
        print(f"  {name:<14} {weight:.6f}")
    total = math.fsum(weights.criteria.values())
    print(f"  {'SOMA':<14} {total:.6f} ({total * 100:.1f}%)")
    if weights.technologies:
        listed = ", ".join(
            f"{name}={weight}" for name, weight in weights.technologies.items()
        )
        print(f"  Pesos de tecnologia: {listed}")
    else:
        print(
            "  Pesos de tecnologia: nenhum listado "
            f"(default_tech_weight={weights.default_tech_weight})"
        )
    print()


def _print_parser_scores(ats_report: Any) -> None:
    """Mostra a nota de cada perfil de parser disponível na configuração."""
    scores = dict(getattr(ats_report, "parser_scores", None) or {})
    print("Notas por parser (matriz de config/parsers.yaml):")
    if not scores:
        print("  (n/d) nenhum perfil de parser disponível")
        print()
        return
    width = max(len(name) for name in scores)
    for name, score in scores.items():
        rendered = "n/d" if score is None else str(score)
        print(f"  {name:<{width}}  {rendered}")
    print()


def _print_match(match_result: Any) -> None:
    """Mostra o score de aderência e a abertura por critério da régua."""
    total = getattr(match_result, "total_score", None)
    header = (
        f"Score de aderência com a vaga: {total if total is not None else 'n/d'}/100"
    )
    print(header)
    if total is None:
        print()
        return
    for item in getattr(match_result, "criteria", ()) or ():
        name = getattr(item, "name", "?")
        score = getattr(item, "s_i", None)
        weight = getattr(item, "peso_efetivo", None)
        points = getattr(item, "contribuicao_pontos", None)
        if score is None or weight is None or points is None:
            print(f"  {name:<14} n/d")
            continue
        print(
            f"  {name:<14} peso {weight:.4f}  nota {score:.3f}  "
            f"contribuição {points:.1f} pontos"
        )
    print()


def _write_report(
    ats_report: Any,
    match_result: Any,
    out_path: str,
    fmt: str = "md",
) -> None:
    """Grava o relatório ``md`` ou ``json`` em ``out_path``.

    Falhas de escrita viram aviso em stderr e não alteram o código de saída:
    a análise determinística já foi impressa em stdout.
    """
    target = Path(out_path)
    if target.is_dir():
        print(
            f"Aviso: --out aponta para um diretório ({target}); o relatório "
            "foi impresso em stdout. Informe um caminho de arquivo.",
            file=sys.stderr,
        )
        from src.report import render_terminal_summary

        print(render_terminal_summary(ats_report, match_result))
        print()
        return
    try:
        if fmt == "json":
            from src.report import write_json_report

            written = write_json_report(ats_report, match_result, target)
        else:
            from src.report import write_markdown_report

            written = write_markdown_report(ats_report, match_result, target)
    except OSError as exc:
        print(
            f"Aviso: não foi possível gravar o relatório em {target} ({exc}); "
            "o relatório continua acima.",
            file=sys.stderr,
        )
        return
    print(f"Relatório gravado em: {written} ({fmt})")
    print()


def run(args: argparse.Namespace) -> int:
    """Executa o pipeline: valida -> carrega configs -> extrai -> avalia -> imprime.

    A ordem importa: as configurações são lidas e validadas antes de qualquer
    processamento, de modo que um YAML inválido nunca chega ao motor de regras
    e o erro sai com exit 2, com a chave problemática na mensagem.
    """
    # Gate: nenhuma leitura ou regra roda antes desta chamada terminar com sucesso.
    resume_path, job_path = validate_inputs(args.resume, args.job)

    weights_path = _config_path(args.weights, DEFAULT_WEIGHTS_PATH)
    parsers_path = _config_path(args.parsers, DEFAULT_PARSERS_PATH)
    # Valida acesso e formato do --weights antes de carregar (US-1.3); a
    # semântica dos pesos (soma, faixas 0-5) segue no loader (US-1.2).
    validate_weights_path(str(weights_path))
    weights, parsers = _load_configs(weights_path, parsers_path)

    job_meta = None
    if args.job_meta:
        try:
            job_meta = load_job_meta(args.job_meta)
        except (TypeError, ValueError) as exc:
            raise InvalidConfigError(f"--job-meta: {exc}") from exc

    resume = _extract_resume(resume_path)
    if args.dump_raw:
        _dump_raw_text(resume, resume_path, args.out)
    job_text = _load_job_text(job_path)

    # Import tardio: matcher traz scikit-learn e não deve pesar nos caminhos
    # de erro/--dump-raw; rules_engine é leve e já era importado aqui.
    from src.matcher import compute_match_score
    from src.rules_engine import evaluate_ats_rules

    ats_report = evaluate_ats_rules(resume, parsers, args.lang)
    ats_report = replace(
        ats_report,
        resume=str(resume_path),
        job=str(job_path),
        weights_source=str(weights.source or weights_path),
        parsers_source=str(parsers.source or parsers_path),
    )
    if resume.alerts:
        # Alertas do parser (ex.: PDF baseado em imagem) vão para o relatório.
        ats_report = replace(
            ats_report,
            notes=(*ats_report.notes, *resume.alerts),
        )
    inputs = build_match_inputs(
        job_text,
        resume.normalized_text,
        tech_weights=weights.technologies,
    )
    for warning in inputs.warnings:
        print(f"Aviso: {warning}", file=sys.stderr)
    match_result = compute_match_score(
        inputs.job,
        inputs.cv,
        weights,
        job_meta=job_meta,
        candidate=weights.candidate,
    )

    _print_report(
        resume_path,
        job_path,
        resume,
        job_text,
        list(ats_report.rules),
        ats_report.overall_score,
        alerts=resume.alerts,
    )
    _print_weights(weights)
    _print_parser_scores(ats_report)
    _print_match(match_result)

    if args.out:
        _write_report(ats_report, match_result, args.out, args.format)
    else:
        from src.report import render_terminal_summary

        print(render_terminal_summary(ats_report, match_result))
        print()

    sys.stdout.flush()

    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada da CLI; devolve o código de saída (sem traceback)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        return run(args)
    except AppError as exc:
        print(f"Erro: {exc.message}", file=sys.stderr)
        if exc.details:
            print(f"Detalhe: {exc.details}", file=sys.stderr)
        return int(exc.exit_code)
    except KeyboardInterrupt:
        print("Erro: interrompido pelo usuário.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - fronteira da CLI
        print(
            f"Erro interno: {type(exc).__name__} (falha inesperada durante "
            "a execução).",
            file=sys.stderr,
        )
        print(
            "Dica: reexecute com --debug para ver o traceback técnico.",
            file=sys.stderr,
        )
        if args.debug:
            traceback.print_exc()
        return EXIT_INTERNAL_ERROR


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

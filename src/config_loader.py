"""Carregamento e normalização das configurações YAML do ATS-Check (US-1.2).

Este módulo implementa a leitura segura (subclasse de ``yaml.SafeLoader``), a
validação de schema e a normalização dos pesos de critério (soma 1.0) das
configurações ``config/weights.yaml`` e ``config/parsers.yaml``.

Contrato de ``config/weights.yaml``::

    version: 1
    criteria:
      Tecnologias: 30
      Cargo: 25
      Nível: 20
      Modalidade: 10
      Localização: 10
      Salário: 5
    technologies:              # opcional; pesos inteiros de 0 a 5
      Python: 5
      Docker: 3
    default_tech_weight: 1     # opcional; peso para techs não listadas

Também é aceito o formato plano, sem a chave ``criteria``: os critérios ficam
direto no topo do documento e ``technologies`` continua separado.

Contrato de ``config/parsers.yaml``::

    version: 1
    parsers:
      Workday:
        description: "..."     # opcional
        weights:
          rende_texto: 1
          uma_coluna_so: 1
          sem_tabela_caixa_texto: 1
          cabecalhos_reconheciveis: 1
          contato_no_corpo: 1
          datas_consistentes: 1

Os pesos dos critérios podem ser arbitrários (inclusive não somando 100%); o
loader os divide pela soma e devolve floats com soma exatamente 1.0 em
``math.fsum``. Pesos de tecnologia NÃO são normalizados: permanecem inteiros
em 0..5, conforme US-4.3. Linhas de parsers são normalizadas para soma 1.0;
o motor de regras (US-3.6) renormaliza novamente apenas as regras mensuráveis.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

try:  # import como pacote
    from .match_metadata import CandidateProfile, parse_candidate
except ImportError:  # import direto (os testes inserem src/ no sys.path)
    from match_metadata import CandidateProfile, parse_candidate

__all__ = [
    "CONFIG_VERSION",
    "CRITERIA_ORDER",
    "RULE_ORDER",
    "ConfigError",
    "ConfigFileError",
    "ConfigSchemaError",
    "ConfigSyntaxError",
    "ParserProfile",
    "ParsersConfig",
    "WeightsConfig",
    "load_parsers_config",
    "load_weights_config",
    "normalize_weights",
]

CONFIG_VERSION = 1

# Ordem canônica dos critérios: define a ordem dos relatórios e a estabilidade
# dos dicionários retornados pelo loader.
CRITERIA_ORDER: tuple[str, ...] = (
    "Tecnologias",
    "Cargo",
    "Nível",
    "Modalidade",
    "Localização",
    "Salário",
)

# Regras estruturais avaliadas pelo engine de ATS (US-3.1 a US-3.5).
RULE_ORDER: tuple[str, ...] = (
    "rende_texto",
    "uma_coluna_so",
    "sem_tabela_caixa_texto",
    "cabecalhos_reconheciveis",
    "contato_no_corpo",
    "datas_consistentes",
)

MIN_TECH_WEIGHT = 0
MAX_TECH_WEIGHT = 5
DEFAULT_TECH_WEIGHT = 1

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
DEFAULT_WEIGHTS_PATH = CONFIG_DIR / "weights.yaml"
DEFAULT_PARSERS_PATH = CONFIG_DIR / "parsers.yaml"


# ---------------------------------------------------------------------------
# Exceções de domínio
# ---------------------------------------------------------------------------


class ConfigError(ValueError):
    """Erro de configuração com mensagem acionável em português."""

    def __init__(self, message: str, *, key: str | None = None) -> None:
        self.key = key
        super().__init__(message)


class ConfigFileError(ConfigError):
    """Falha de leitura ou ausência do arquivo de configuração."""


class ConfigSyntaxError(ConfigError):
    """O arquivo YAML não pôde ser analisado (sintaxe inválida)."""


class ConfigSchemaError(ConfigError):
    """O YAML é sintaticamente válido, mas viola o schema esperado."""


# ---------------------------------------------------------------------------
# Utilitários de validação
# ---------------------------------------------------------------------------


def _fold_key(value: str) -> str:
    """Minúsculas, sem acentos e sem espaços nas pontas (para chaves)."""
    normalized = unicodedata.normalize("NFKD", value)
    without_accents = "".join(
        character for character in normalized if not unicodedata.combining(character)
    )
    return without_accents.casefold().strip()


def _tech_key(value: str) -> str:
    """Chave de comparação case-insensitive para tecnologias (sem tirar acentos)."""
    return unicodedata.normalize("NFKC", value).casefold().strip()


_CRITERIA_ALIASES: dict[str, str] = {
    "tecnologias": "Tecnologias",
    "stack": "Tecnologias",
    "techs": "Tecnologias",
    "cargo": "Cargo",
    "titulo": "Cargo",
    "title": "Cargo",
    "nivel": "Nível",
    "senioridade": "Nível",
    "modalidade": "Modalidade",
    "modelo": "Modalidade",
    "localizacao": "Localização",
    "local": "Localização",
    "regiao": "Localização",
    "region": "Localização",
    "salario": "Salário",
    "salary": "Salário",
}


def _canonical_criterion(key: str) -> str | None:
    return _CRITERIA_ALIASES.get(_fold_key(key))


def _expect_mapping(value: Any, label: str, path: Path) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ConfigSchemaError(
            f"'{label}' em '{path}' deve ser um mapa YAML (chave: valor); "
            f"recebido {type(value).__name__}."
        )
    return value


def _as_number(value: Any, label: str, path: Path) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigSchemaError(
            f"'{label}' em '{path}' deve ser numérico; "
            f"recebido {value!r} ({type(value).__name__})."
        )
    number = float(value)
    if not math.isfinite(number):
        raise ConfigSchemaError(
            f"'{label}' em '{path}' deve ser finito; recebido {value!r}."
        )
    if number < 0:
        raise ConfigSchemaError(
            f"'{label}' em '{path}' não pode ser negativo; recebido {number:g}."
        )
    return number


def _as_tech_weight(value: Any, label: str, path: Path) -> int:
    """Valida um peso de tecnologia: inteiro em 0..5 (aceita 3.0)."""
    if isinstance(value, bool):
        raise ConfigSchemaError(
            f"'{label}' em '{path}' deve ser um inteiro em 0..5; "
            f"recebido booleano {value!r}."
        )
    if isinstance(value, float):
        if not value.is_integer():
            raise ConfigSchemaError(
                f"'{label}' em '{path}' deve ser inteiro em 0..5; recebido {value!r}."
            )
        value = int(value)
    if not isinstance(value, int):
        raise ConfigSchemaError(
            f"'{label}' em '{path}' deve ser um inteiro em 0..5; "
            f"recebido {value!r} ({type(value).__name__})."
        )
    if not MIN_TECH_WEIGHT <= value <= MAX_TECH_WEIGHT:
        raise ConfigSchemaError(
            f"'{label}' em '{path}' está fora do intervalo inteiro "
            f"{MIN_TECH_WEIGHT}..{MAX_TECH_WEIGHT}; recebido {value}."
        )
    return value


def _check_version(raw: Mapping[str, Any], path: Path, kind: str) -> None:
    version = raw.get("version", CONFIG_VERSION)
    if isinstance(version, bool) or not isinstance(version, int):
        raise ConfigSchemaError(
            f"'version' em '{path}' deve ser inteiro; recebido {version!r}."
        )
    if version != CONFIG_VERSION:
        raise ConfigSchemaError(
            f"versão {version} de '{kind}' não suportada em '{path}'; "
            f"este loader suporta a versão {CONFIG_VERSION}."
        )


def _format_yaml_error(exc: yaml.YAMLError, path: Path, text: str) -> str:
    """Formata o erro do PyYAML apontando linha, coluna e a chave envolvida."""
    mark = getattr(exc, "problem_mark", None)
    line = column = None
    if mark is not None:
        line = mark.line + 1
        column = mark.column + 1

    problem = getattr(exc, "problem", None) or str(exc)
    context = getattr(exc, "context", None)

    lines = text.splitlines()
    snippet = ""
    if line is not None and 1 <= line <= len(lines):
        source_line = lines[line - 1]
        snippet = f"\n  {line:>4} | {source_line}"
        if column is not None:
            snippet += f"\n       | {' ' * max(0, column - 1)}^"
        stripped = source_line.lstrip()
        if stripped and not stripped.startswith(("#", ":")) and ":" in stripped:
            key = stripped.split(":", 1)[0].strip()
            if key:
                snippet += f"\n    Chave envolvida: '{key}'"

    message = f"erro de sintaxe YAML em '{path}'"
    if line is not None:
        message += f" (linha {line}"
        if column is not None:
            message += f", coluna {column}"
        message += ")"
    message += f": {problem}"
    if context:
        message += f" — {context}"
    message += snippet
    message += "\nCorrija a sintaxe do arquivo e tente novamente."
    return message


class _UniqueKeyLoader(yaml.SafeLoader):
    """``SafeLoader`` que rejeita chaves duplicadas em mappings.

    O YAML permite que a última chave vence silenciosamente; isso pode mascarar
    um erro de digitação (ex.: ``Tecnologias`` definido duas vezes).
    """


def _construct_mapping(
    loader: yaml.SafeLoader, node: yaml.Node, deep: bool = False
) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            hash(key)
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"chave não utilizável como chave de mapping: {key!r}",
                key_node.start_mark,
            ) from exc
        if key in mapping:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"chave duplicada: {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping
)


def _read_yaml(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise ConfigFileError(
            f"arquivo de configuração não encontrado: {path}"
        ) from exc
    except IsADirectoryError as exc:
        raise ConfigFileError(
            f"caminho de configuração é um diretório, esperava um arquivo: {path}"
        ) from exc
    except PermissionError as exc:
        raise ConfigFileError(f"sem permissão de leitura em: {path}") from exc
    except OSError as exc:
        raise ConfigFileError(f"falha ao ler '{path}': {exc.strerror or exc}") from exc

    if not text.strip():
        raise ConfigSchemaError(f"arquivo de configuração vazio: {path}")

    try:
        return yaml.load(text, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ConfigSyntaxError(_format_yaml_error(exc, path, text)) from exc


def _resolve_path(path: str | Path | None, default: Path) -> Path:
    if path is None:
        return default
    return Path(path).expanduser()


# ---------------------------------------------------------------------------
# Normalização de pesos
# ---------------------------------------------------------------------------


def _is_exactly_one(total: float) -> bool:
    """Compara com 1.0 sem igualdade direta de ponto flutuante."""
    return math.isclose(total, 1.0, rel_tol=0.0, abs_tol=0.0)


def _force_unit_sum(normalized: dict[str, float]) -> dict[str, float]:
    """Ajusta o maior peso para que soma e ``math.fsum`` sejam exatamente 1.0.

    A tentativa mantém os valores já corretos quando eles somam 1.0 naturalmente
    (caso do exemplo da história de usuário) e apenas corrige o último ulp quando
    a aritmética de ponto flutuante deixou resto.
    """
    if _is_exactly_one(math.fsum(normalized.values())) and _is_exactly_one(
        sum(normalized.values())
    ):
        return normalized

    largest_key = max(normalized, key=normalized.get)
    others = [value for key, value in normalized.items() if key != largest_key]
    base = 1.0 - math.fsum(others)

    candidates = [base]
    value = base
    for _ in range(32):
        value = math.nextafter(value, math.inf)
        candidates.append(value)
    value = base
    for _ in range(32):
        value = math.nextafter(value, -math.inf)
        candidates.append(value)

    for candidate in candidates:
        trial = dict(normalized)
        trial[largest_key] = candidate
        if _is_exactly_one(math.fsum(trial.values())) and _is_exactly_one(
            sum(trial.values())
        ):
            return trial

    # Fallback: correção baseada em fsum (exata na soma matemática, mesmo que
    # a soma sequencial 1.0 fique um ulp abaixo por arranjo de ordem).
    trial = dict(normalized)
    trial[largest_key] = base
    return trial


def normalize_weights(raw_weights: Mapping[str, float]) -> dict[str, float]:
    """Normaliza pesos arbitrários para soma 1.0.

    Parâmetros
    ----------
    raw_weights:
        Mapeamento ``critério -> peso``. Valores devem ser finitos, não negativos
        e a soma deve ser maior que zero. O dicionário de entrada não é mutado.

    Retorna
    -------
    dict[str, float]
        Novo dicionário com os mesmos clientes e ``math.fsum(valores) == 1.0``
        (e, na prática, ``sum(valores) == 1.0``).

    Levanta
    ------
    ConfigError
        Se o mapeamento estiver vazio, contiver chave inválida, peso negativo,
        peso não finito ou soma zero.
    TypeError
        Se ``raw_weights`` não for um mapeamento.
    """
    if not isinstance(raw_weights, Mapping):
        raise TypeError("raw_weights deve ser um mapeamento chave -> peso.")

    cleaned: dict[str, float] = {}
    for key, value in raw_weights.items():
        if not isinstance(key, str) or not key.strip():
            raise ConfigError(
                f"chave de peso inválida: {key!r} (nome vazio ou não textual).",
                key=str(key),
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(
                f"peso da chave '{key}' deve ser numérico; "
                f"recebido {value!r} ({type(value).__name__}).",
                key=key,
            )
        number = float(value)
        if not math.isfinite(number):
            raise ConfigError(
                f"peso da chave '{key}' deve ser finito; recebido {value!r}.",
                key=key,
            )
        if number < 0:
            raise ConfigError(
                f"peso negativo não é permitido: '{key}' = {number:g}.",
                key=key,
            )
        cleaned[key] = number

    try:
        total = math.fsum(cleaned.values())
    except OverflowError:
        # fsum pode estourar com valores próximos de 1e308; nesse caso escala.
        total = math.inf
    if total == 0:
        raise ConfigError(
            "a soma dos pesos é zero; impossível normalizar (todos os pesos são 0)."
        )
    if not math.isfinite(total):
        scale = max(cleaned.values())
        scaled = {key: value / scale for key, value in cleaned.items()}
        total = math.fsum(scaled.values())
        if total == 0 or not math.isfinite(total):
            raise ConfigError(
                "a soma dos pesos estourou a precisão disponível; ajuste os valores."
            )
        cleaned = scaled

    normalized = {key: value / total for key, value in cleaned.items()}
    return _force_unit_sum(normalized)


# ---------------------------------------------------------------------------
# Modelos tipados
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WeightsConfig:
    """Pesos normalizados dos critérios e pesos individuais de tecnologia."""

    criteria: Mapping[str, float]
    technologies: Mapping[str, int]
    default_tech_weight: int = DEFAULT_TECH_WEIGHT
    source: Path | None = None
    candidate: CandidateProfile | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "criteria", MappingProxyType(dict(self.criteria)))
        object.__setattr__(
            self, "technologies", MappingProxyType(dict(self.technologies))
        )
        if self.candidate is not None and not isinstance(
            self.candidate, CandidateProfile
        ):
            raise ConfigError(
                "WeightsConfig.candidate deve ser CandidateProfile ou None."
            )
        if not self.criteria:
            raise ConfigError("WeightsConfig sem critérios.")
        if set(self.criteria) != set(CRITERIA_ORDER):
            missing = [name for name in CRITERIA_ORDER if name not in self.criteria]
            extra = [name for name in self.criteria if name not in CRITERIA_ORDER]
            details = []
            if missing:
                details.append(f"ausentes: {', '.join(missing)}")
            if extra:
                details.append(f"desconhecidos: {', '.join(extra)}")
            raise ConfigError(
                f"WeightsConfig com critérios inválidos ({'; '.join(details)})."
            )
        if not all(
            math.isfinite(weight) and weight >= 0 for weight in self.criteria.values()
        ):
            raise ConfigError("WeightsConfig com peso de critério inválido.")
        if not all(
            isinstance(weight, int)
            and not isinstance(weight, bool)
            and MIN_TECH_WEIGHT <= weight <= MAX_TECH_WEIGHT
            for weight in self.technologies.values()
        ):
            raise ConfigError("WeightsConfig com peso de tecnologia fora de 0..5.")
        if not MIN_TECH_WEIGHT <= self.default_tech_weight <= MAX_TECH_WEIGHT:
            raise ConfigError("default_tech_weight fora de 0..5.")

    def criterion(self, name: str) -> float:
        """Retorna o peso normalizado de um critério (aceita aliases)."""
        canonical = _canonical_criterion(name)
        if canonical is None:
            raise ConfigError(
                f"critério desconhecido: '{name}'. "
                f"Critérios válidos: {', '.join(CRITERIA_ORDER)}."
            )
        try:
            return self.criteria[canonical]
        except KeyError as exc:
            raise ConfigError(
                f"critério '{canonical}' não presente na configuração."
            ) from exc

    def tech_weight(self, tech: str) -> int:
        """Retorna o peso da tecnologia (0..5), case-insensitive, ou o default."""
        key = _tech_key(tech)
        for name, weight in self.technologies.items():
            if _tech_key(name) == key:
                return weight
        return self.default_tech_weight


@dataclass(frozen=True)
class ParserProfile:
    """Perfil de parser com pesos normalizados das regras estruturais."""

    name: str
    weights: Mapping[str, float]
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))
        missing = [rule for rule in RULE_ORDER if rule not in self.weights]
        extra = [rule for rule in self.weights if rule not in RULE_ORDER]
        if missing or extra:
            details = []
            if missing:
                details.append(f"ausentes: {', '.join(missing)}")
            if extra:
                details.append(f"desconhecidos: {', '.join(extra)}")
            raise ConfigError(
                f"ParserProfile '{self.name}' com regras inválidas ({'; '.join(details)})."
            )
        if not _is_exactly_one(math.fsum(self.weights.values())):
            raise ConfigError(
                f"ParserProfile '{self.name}' com pesos não normalizados "
                f"(soma {math.fsum(self.weights.values())!r})."
            )


@dataclass(frozen=True)
class ParsersConfig:
    """Matriz de pesos por parser de ATS."""

    parsers: Mapping[str, ParserProfile]
    rules: tuple[str, ...] = RULE_ORDER
    source: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "parsers", MappingProxyType(dict(self.parsers)))
        if not self.parsers:
            raise ConfigError("ParsersConfig sem perfis de parser.")
        for name, profile in self.parsers.items():
            if not isinstance(profile, ParserProfile):
                raise ConfigError(f"ParsersConfig: entry '{name}' não é ParserProfile.")
        if set(self.rules) != set(RULE_ORDER):
            raise ConfigError(
                "ParsersConfig.rules deve conter exatamente as regras canônicas."
            )

    def get(self, name: str) -> ParserProfile:
        """Retorna o perfil pelo nome (case-insensitive) ou levanta ConfigError."""
        if name in self.parsers:
            return self.parsers[name]
        folded = _fold_key(name)
        for key, profile in self.parsers.items():
            if _fold_key(key) == folded:
                return profile
        available = ", ".join(self.parsers)
        raise ConfigError(
            f"perfil de parser desconhecido: '{name}'. Perfis disponíveis: {available}."
        )

    def rule_weights(self, name: str) -> dict[str, float]:
        """Cópia dos pesos normalizados de um perfil, na ordem canônica."""
        profile = self.get(name)
        return {rule: profile.weights[rule] for rule in RULE_ORDER}


# ---------------------------------------------------------------------------
# Carregamento das configurações
# ---------------------------------------------------------------------------


def _validate_criteria(criteria_raw: Mapping[str, Any], path: Path) -> dict[str, float]:
    collected: dict[str, float] = {}
    origin: dict[str, str] = {}

    for key, value in criteria_raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ConfigSchemaError(
                f"chave de critério inválida em '{path}': {key!r} "
                "(nome vazio ou não textual)."
            )
        canonical = _canonical_criterion(key)
        if canonical is None:
            raise ConfigSchemaError(
                f"chave de critério desconhecida em '{path}': '{key}'. "
                f"Critérios válidos: {', '.join(CRITERIA_ORDER)}. "
                f"Aliases aceitos: stack, techs, titulo, title, senioridade, "
                f"modelo, local, regiao, region, salary."
            )
        if canonical in origin:
            raise ConfigSchemaError(
                f"critério '{canonical}' definido mais de uma vez em '{path}' "
                f"(chaves '{origin[canonical]}' e '{key}')."
            )
        origin[canonical] = key
        collected[canonical] = _as_number(value, f"critério '{canonical}'", path)

    missing = [name for name in CRITERIA_ORDER if name not in collected]
    if missing:
        raise ConfigSchemaError(
            f"critérios obrigatórios ausentes em '{path}': "
            f"{', '.join(missing)}. "
            f"Critérios encontrados: {', '.join(collected) or '(nenhum)'}."
        )
    return {name: collected[name] for name in CRITERIA_ORDER}


def _validate_technologies(
    technologies_raw: Mapping[str, Any] | None, path: Path
) -> dict[str, int]:
    if technologies_raw is None:
        return {}
    if not isinstance(technologies_raw, dict):
        raise ConfigSchemaError(
            f"'technologies' em '{path}' deve ser um mapa nome->peso; "
            f"recebido {type(technologies_raw).__name__}."
        )

    technologies: dict[str, int] = {}
    seen: dict[str, str] = {}
    for name, value in technologies_raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigSchemaError(
                f"chave de tecnologia inválida em '{path}': {name!r} "
                "(nome vazio ou não textual)."
            )
        key = _tech_key(name)
        if key in seen:
            raise ConfigSchemaError(
                f"tecnologia '{name}' duplicada em '{path}' "
                f"(já definida como '{seen[key]}')."
            )
        seen[key] = name
        technologies[name] = _as_tech_weight(value, f"tecnologia '{name}'", path)
    return technologies


def load_weights_config(path: str | Path | None = None) -> WeightsConfig:
    """Lê e valida ``config/weights.yaml``, normalizando os critérios.

    Parâmetros
    ----------
    path:
        Caminho do YAML. Se ``None``, usa ``config/weights.yaml`` ao lado da
        raiz do repositório (resolvido a partir deste módulo).

    Retorna
    -------
    WeightsConfig
        Critérios normalizados (soma 1.0) e tecnologias com pesos inteiros
        em 0..5.

    Levanta
    ------
    ConfigFileError, ConfigSyntaxError, ConfigSchemaError
        Com mensagem em português apontando arquivo, linha/chave e motivo.
    """
    source = _resolve_path(path, DEFAULT_WEIGHTS_PATH)
    raw = _read_yaml(source)

    if not isinstance(raw, dict):
        raise ConfigSchemaError(
            f"configuração de pesos em '{source}' deve ser um mapa YAML "
            f"(raiz com 'criteria'/'technologies'); recebido {type(raw).__name__}."
        )
    _check_version(raw, source, "configuração de pesos")

    meta_keys = {"version", "technologies", "default_tech_weight", "candidate"}
    if "criteria" in raw:
        criteria_raw = raw["criteria"]
        unknown = set(raw) - meta_keys - {"criteria"}
        if unknown:
            raise ConfigSchemaError(
                f"chaves desconhecidas em '{source}': "
                f"{', '.join(sorted(map(str, unknown)))}. "
                f"Chaves aceitas: version, criteria, technologies, "
                f"default_tech_weight, candidate."
            )
    else:
        # Formato plano: critérios direto no topo; technologies é separado.
        criteria_raw = {
            key: value for key, value in raw.items() if key not in meta_keys
        }

    criteria = _validate_criteria(
        _expect_mapping(criteria_raw, "'criteria'", source), source
    )
    technologies = _validate_technologies(raw.get("technologies"), source)
    default_weight = _as_tech_weight(
        raw.get("default_tech_weight", DEFAULT_TECH_WEIGHT),
        "default_tech_weight",
        source,
    )
    candidate_raw = raw.get("candidate")
    if candidate_raw is None:
        candidate = None
    else:
        try:
            candidate = parse_candidate(candidate_raw)
        except (TypeError, ValueError) as exc:
            raise ConfigSchemaError(f"candidate em '{source}': {exc}") from exc

    try:
        normalized_criteria = normalize_weights(criteria)
    except ConfigError as exc:
        raise ConfigSchemaError(f"configuração de pesos em '{source}': {exc}") from exc

    return WeightsConfig(
        criteria=normalized_criteria,
        technologies=technologies,
        default_tech_weight=default_weight,
        source=source,
        candidate=candidate,
    )


def load_parsers_config(path: str | Path | None = None) -> ParsersConfig:
    """Lê e valida ``config/parsers.yaml``, normalizando cada perfil.

    Parâmetros
    ----------
    path:
        Caminho do YAML. Se ``None``, usa ``config/parsers.yaml`` ao lado da
        raiz do repositório.

    Retorna
    -------
    ParsersConfig
        Perfis com pesos normalizados (soma 1.0 por perfil) para as seis regras
        canônicas.

    Levanta
    ------
    ConfigFileError, ConfigSyntaxError, ConfigSchemaError
        Com mensagem em português apontando arquivo, parser/chave e motivo.
    """
    source = _resolve_path(path, DEFAULT_PARSERS_PATH)
    raw = _read_yaml(source)

    if not isinstance(raw, dict):
        raise ConfigSchemaError(
            f"configuração de parsers em '{source}' deve ser um mapa YAML "
            f"(raiz com 'parsers'); recebido {type(raw).__name__}."
        )
    _check_version(raw, source, "configuração de parsers")

    unknown = set(raw) - {"version", "parsers"}
    if unknown:
        raise ConfigSchemaError(
            f"chaves desconhecidas em '{source}': "
            f"{', '.join(sorted(map(str, unknown)))}. "
            f"Chaves aceitas: version, parsers."
        )

    parsers_raw = _expect_mapping(
        raw.get("parsers"), f"'parsers' em '{source}'", source
    )
    if not parsers_raw:
        raise ConfigSchemaError(f"nenhum perfil de parser definido em '{source}'.")

    profiles: dict[str, ParserProfile] = {}
    seen_names: dict[str, str] = {}

    for name, entry in parsers_raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigSchemaError(
                f"chave de parser inválida em '{source}': {name!r} "
                "(nome vazio ou não textual)."
            )
        folded = _fold_key(name)
        if folded in seen_names:
            raise ConfigSchemaError(
                f"parser '{name}' duplicado em '{source}' "
                f"(já definido como '{seen_names[folded]}')."
            )
        seen_names[folded] = name

        if not isinstance(entry, dict):
            raise ConfigSchemaError(
                f"parser '{name}' em '{source}' deve ser um mapa com "
                f"'weights'; recebido {type(entry).__name__}."
            )
        unknown_entry = set(entry) - {"description", "weights"}
        if unknown_entry:
            raise ConfigSchemaError(
                f"parser '{name}' em '{source}': chaves desconhecidas "
                f"{', '.join(sorted(map(str, unknown_entry)))}. "
                f"Chaves aceitas: description, weights."
            )

        weights_raw = entry.get("weights")
        if not isinstance(weights_raw, dict):
            raise ConfigSchemaError(
                f"parser '{name}' em '{source}': chave 'weights' é obrigatória "
                f"e deve ser um mapa regra->peso; recebido "
                f"{type(weights_raw).__name__}."
            )

        missing = [rule for rule in RULE_ORDER if rule not in weights_raw]
        if missing:
            raise ConfigSchemaError(
                f"parser '{name}' em '{source}': pesos ausentes para as regras "
                f"{', '.join(missing)}."
            )
        extra = [rule for rule in weights_raw if rule not in RULE_ORDER]
        if extra:
            raise ConfigSchemaError(
                f"parser '{name}' em '{source}': regras desconhecidas "
                f"{', '.join(map(str, extra))}. "
                f"Regras válidas: {', '.join(RULE_ORDER)}."
            )

        validated = {
            rule: _as_number(
                weights_raw[rule], f"parser '{name}' / regra '{rule}'", source
            )
            for rule in RULE_ORDER
        }
        try:
            normalized = normalize_weights(validated)
        except ConfigError as exc:
            raise ConfigSchemaError(f"parser '{name}' em '{source}': {exc}") from exc

        description = entry.get("description", "")
        if not isinstance(description, str):
            raise ConfigSchemaError(
                f"parser '{name}' em '{source}': 'description' deve ser texto; "
                f"recebido {description!r}."
            )
        profiles[name] = ParserProfile(
            name=name,
            weights=normalized,
            description=description,
        )

    return ParsersConfig(parsers=profiles)

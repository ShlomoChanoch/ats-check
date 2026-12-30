"""Vocabulário base de detecção de tecnologias.

Esta camada é apenas de detecção: os pesos continuam em ``config/weights.yaml``.
Um YAML com ``technologies`` vazio não deve zerar a extração, por isso o
vocabulário base é separado dos pesos customizados.

As fronteiras de token são ``(?<![0-9A-Za-z_])`` / ``(?![0-9A-Za-z_])`` em
vez de ``\\b``: isso evita que ``Java`` casar dentro de ``JavaScript`` e ainda
assim aceita termos com símbolos (``CI/CD``, ``C#``, ``.NET``, ``C++``,
``Node.js``).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping

# Nome canônico -> aliases. A ordem dos aliases não importa; a pontuação do
# padrão é feita por tamanho decrescente para o mais específico vencer.
_TECH_ALIASES: dict[str, tuple[str, ...]] = {
    "AWS": ("aws", "amazon web services"),
    "Ansible": ("ansible",),
    "ArgoCD": ("argocd", "argo cd"),
    "Azure": ("azure", "microsoft azure", "azure cloud"),
    "Backstage": ("backstage",),
    "Bash": ("bash",),
    "C#": ("c#", "c sharp"),
    "C++": ("c++", "cpp"),
    "CI/CD": ("ci/cd", "continuous integration"),
    "Cloudflare": ("cloudflare",),
    "Helm": ("helm",),
    "Docker": ("docker", "docker engine"),
    "Docker Swarm": ("docker swarm", "swarm"),
    "Podman": ("podman", "podman engine"),
    "GCP": ("gcp", "google cloud", "google cloud platform"),
    "GitLab CI/CD": ("gitlab ci/cd", "gitlab ci"),
    "GitHub Actions": ("github actions",),
    "Grafana": ("grafana",),
    "Go": ("go",),
    "Java": ("java",),
    "JavaScript": ("javascript", "node.js", "nodejs"),
    "Jenkins": ("jenkins",),
    "Karma": ("karma",),
    "Kubernetes": ("kubernetes", "k8s", "k0s", "k3s", "kubectl"),
    "LangChain": ("langchain", "lang chain"),
    "Linux": (
        "linux",
        "ubuntu",
        "debian",
        "rocky linux",
        "alma linux",
        "rhel",
        "red hat enterprise linux",
        "red hat linux",
        "oracle linux",
        "centos",
        "centos stream",
        "fedora",
        "arch linux",
        "suse",
        "opensuse",
    ),
    "Longhorn": ("longhorn",),
    "MongoDB": ("mongodb",),
    "MySQL": ("mysql",),
    "Nginx": ("nginx", "engine x"),
    "Ollama": ("ollama",),
    "OCI": (
        "oci",
        "oracle cloud infrastructure",
        "oracle cloud",
        "oci resource manager",
    ),
    "OpenSearch": ("opensearch",),
    "OpenTelemetry": ("opentelemetry", "open telemetry", "otel"),
    "OpenShift": ("openshift", "red hat openshift"),
    "PostgreSQL": ("postgresql", "postgres", "cloudnativepg"),
    "Prometheus": ("prometheus",),
    "Python": ("python",),
    "RabbitMQ": ("rabbitmq",),
    "Redis": ("redis",),
    "SonarQube": ("sonarqube", "sonar"),
    "SQL": ("sql",),
    "Terraform": ("terraform",),
    "OpenTofu": ("opentofu",),
    "Traefik": ("traefik",),
    "Trivy": ("trivy",),
    "TypeScript": ("typescript", "ts"),
    ".NET": (".net", "asp.net"),
    "Kafka": ("kafka",),
    "FinOps": ("finops",),
}


def normalize_tech_name(name: str) -> str:
    """Normaliza um nome de tecnologia para comparação (NFKC + casefold)."""
    if not isinstance(name, str):
        raise TypeError("tech name must be a string")
    return unicodedata.normalize("NFKC", name).casefold().strip()


def _build_pattern(
    entries: Mapping[str, tuple[str, ...]],
) -> tuple[re.Pattern[str] | None, dict[str, str]]:
    """Monta o regex e a tabela alias -> nome canônico.

    Alternância ordenada por tamanho decrescente: ``GitLab CI/CD`` é testado
    antes de ``CI/CD``, e ``JavaScript`` antes de ``Java``. As fronteiras
    impedem match de substring sem excluir termos que começam/terminam com
    símbolo.
    """
    lookup: dict[str, str] = {}
    originals: dict[str, str] = {}

    for canonical, aliases in entries.items():
        for alias in (canonical, *aliases):
            key = normalize_tech_name(alias)
            if not key:
                continue
            lookup[key] = canonical
            originals[key] = alias

    if not originals:
        return None, lookup

    ordered = sorted(originals.items(), key=lambda item: len(item[0]), reverse=True)
    alternation = "|".join(re.escape(alias) for alias, _ in ordered)
    pattern = re.compile(
        rf"(?<![0-9A-Za-z_])(?:{alternation})(?![0-9A-Za-z_])",
        re.IGNORECASE,
    )
    return pattern, lookup


def extract_technologies(
    text: str,
    extra_weights: Mapping[str, int] | None = None,
) -> list[str]:
    """Extrai tecnologias canônicas de ``text``, em ordem de primeira aparição.

    ``extra_weights`` pode ser o mapa ``technologies`` do ``weights.yaml``:
    suas chaves entram no vocabulário de detecção (inclusive nomes customizados),
    mas o peso não é aplicado aqui. Peso 0 é decidido em ``compute_tech_score``,
    que remove a tecnologia dos dois lados da conta.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    entries = dict(_TECH_ALIASES)
    if extra_weights:
        for tech in extra_weights:
            entries.setdefault(tech, (tech,))

    pattern, lookup = _build_pattern(entries)
    if pattern is None:
        return []

    found: list[str] = []
    seen: set[str] = set()
    for match in pattern.finditer(text):
        canonical = lookup.get(normalize_tech_name(match.group(0)))
        if canonical and canonical not in seen:
            seen.add(canonical)
            found.append(canonical)
    return found

# ATS-Check

![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![Local-first](https://img.shields.io/badge/execu%C3%A7%C3%A3o-100%25%20local-brightgreen)
![CLI](https://img.shields.io/badge/interface-CLI-informational)

Auditoria local de currículos frente a uma descrição de vaga, direto no terminal e sem servidor web.

O **ATS-Check** extrai o texto de currículos em `.pdf`, `.docx`, `.txt` ou `.md`, executa um checklist determinístico de legibilidade/parsagem para sistemas ATS e calcula um **score de aderência (0–100)** com régua de pesos configurável — tudo 100% offline, sem enviar seus dados pessoais para terceiros.

> **Transparência:** as notas por parser (Workday, Greenhouse, Taleo, Lever, iCIMS, Resume Matcher e open-resume) são **estimativas** baseadas em regras documentadas de leitura e estrutura. Elas não garantem aprovação, triagem nem resultado em um ATS real, pois cada plataforma possui filtros e critérios próprios.

## Principais recursos

- **Privacidade por padrão:** execução 100% local, offline e determinística, sem chamadas externas nem envio de dados a terceiros.
- **Múltiplos formatos de entrada:** lê currículos em `.pdf`, `.docx`, `.txt` e `.md`, e vagas em `.txt` ou `.md`.
- **Checklist de legibilidade ATS:** avalia volume de texto extraível, layout de coluna única, tabelas/caixas de texto, cabeçalhos bilíngues (`pt`/`en`), dados de contato no corpo e consistência de datas.
- **Score de aderência configurável:** pondera tecnologias, cargo, nível, modalidade, localização e salário via `config/weights.yaml`.
- **Relatórios portáteis:** gera resumo no terminal e relatórios completos em **Markdown** ou **JSON**, além de auditoria do texto cru extraído (`--dump-raw`).

## Requisitos

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** (recomendado) ou `pip`

## Instalação

Clone o repositório e instale a partir da raiz do projeto:

### Com `uv` (recomendado)

```bash
git clone <url-do-repositorio>
cd ats-check
uv sync
```

Para desenvolvimento (testes e lint):

```bash
uv sync --extra dev
```

### Com `pip`

```bash
git clone <url-do-repositorio>
cd ats-check
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e .
```

## Uso rápido

Com `uv`, execute sem precisar ativar o ambiente virtual:

```bash
uv run ats-check \
  --resume curriculo.pdf \
  --job vaga.md \
  --out relatorio.md
```

Se instalou com `pip` em um ambiente ativado, rode diretamente:

```bash
ats-check --resume curriculo.pdf --job vaga.md --out relatorio.md
```

O comando valida os arquivos, extrai e normaliza o texto, avalia as regras ATS, calcula a aderência à vaga, imprime o resumo no terminal e grava o relatório em `relatorio.md` (criando o diretório de destino se necessário).

## Opções da CLI

### Obrigatórias

| Flag | Descrição |
| :--- | :--- |
| `--resume CAMINHO` | Currículo a analisar (`.pdf`, `.docx`, `.txt` ou `.md`). |
| `--job CAMINHO` | Descrição da vaga (`.txt` ou `.md`). |

### Opcionais

| Flag | Padrão | Descrição |
| :--- | :--- | :--- |
| `--weights CAMINHO` | `config/weights.yaml` | Régua de pesos dos critérios e tecnologias. |
| `--parsers CAMINHO` | `config/parsers.yaml` | Perfis de parser e matriz de pesos das regras ATS. |
| `--out CAMINHO` | — | Grava o relatório no caminho indicado. Sem `--out`, exibe apenas o resumo no terminal. |
| `--format md\|json` | `md` | Formato do arquivo salvo em `--out`. |
| `--lang pt\|en` | `pt` | Idioma do currículo para as regras bilíngues. |
| `--dump-raw` | desligado | Imprime o texto cru antes da normalização e, com `--out`, grava `<relatorio>.raw.txt` ao lado. |
| `--debug` | desligado | Exibe o traceback completo em erros internos inesperados. |
| `--version` | — | Mostra a versão e sai com `0`. |
| `-h , --help` | — | Mostra a ajuda e sai com `0`. |

> Caminhos relativos são resolvidos a partir do diretório atual. Os arquivos padrão de `config/` são resolvidos a partir do pacote instalado, permitindo rodar o comando de qualquer pasta.

### Códigos de saída

| Código | Significado |
| :---: | :--- |
| `0` | Sucesso (relatório gerado ou resumo impresso). |
| `1` | Erro interno inesperado (use `--debug` para detalhes). |
| `2` | Erro de entrada ou configuração (arquivo ausente, vazio, extensão inválida, YAML malformado ou argumento inválido). |

## Exemplos

### Apenas resumo no terminal

```bash
uv run ats-check --resume curriculo.pdf --job vaga.txt
```

### Relatório em JSON

```bash
uv run ats-check \
  --resume curriculo.pdf \
  --job vaga.txt \
  --out relatorio.json \
  --format json
```

### Inspecionar o texto cru extraído (`--dump-raw`)

```bash
uv run ats-check \
  --resume curriculo.pdf \
  --job vaga.txt \
  --out relatorio.md \
  --dump-raw
```

Gera `relatorio.md` e `relatorio.raw.txt`, útil para verificar exatamente o que o parser conseguiu ler do PDF/DOCX.

### Currículo em inglês

```bash
uv run ats-check \
  --resume resume.pdf \
  --job job.md \
  --out report-en.md \
  --lang en
```

### Pesos personalizados

```bash
uv run ats-check \
  --resume curriculo.pdf \
  --job vaga.txt \
  --weights meus-pesos.yaml \
  --out relatorio.md
```

## Formatos de saída

- **Terminal:** exibe o checklist de regras (`ok`, `atencao`, `alerta`, `n/d`), a nota de legibilidade, as notas por parser e o score por critério. Regras marcadas como `n/d` não são mensuráveis no texto puro e não entram na média como zero.
- **Markdown (`--format md`):** relatório estruturado com nota geral, tabela por parser, explicação de cada regra, aviso de transparência, abertura do score da vaga por critério e lista de palavras-chave encontradas/ausentes ordenadas por peso.
- **JSON (`--format json`):** saída estruturada contendo `schema_version`, `ats_parsing`, `job_match`, `keywords` e `transparency_note`.

## Configuração

### `config/weights.yaml`

Controla os pesos dos seis critérios de aderência e a importância individual de cada tecnologia:

```yaml
version: 1

criteria:
  Tecnologias: 30
  Cargo: 25
  Nível: 20
  Modalidade: 10
  Localização: 10
  Salário: 5

technologies:
  Python: 5
  Docker: 3

default_tech_weight: 1
```

- Os pesos de `criteria` são normalizados automaticamente para somar `1.0` (não precisam somar 100). Definir um critério como `0` remove-o do cálculo.
- Em `technologies`, a comparação é case-insensitive e aceita valores de `0` a `5` (`0` ignora a tecnologia nos dois lados; `1..5` aumenta o peso no score de stack).
- Tecnologias não listadas usam `default_tech_weight` (padrão `1`).

### `config/parsers.yaml`

Define os perfis de parser (Workday, Greenhouse, Taleo, Lever, iCIMS, Resume Matcher e open-resume) e o peso de cada regra estrutural por perfil. Você pode fornecer um arquivo customizado via `--parsers`.

## Container (experimental)

O repositório inclui um `Containerfile` multi-stage para empacotamento offline, ainda em fase experimental (a imagem base atual está em `python:3.11-slim`, enquanto o projeto requer Python 3.12+). Para uso imediato, recomenda-se a instalação local via `uv` ou `pip`.

## Desenvolvimento e testes

Com as dependências de desenvolvimento instaladas (`uv sync --extra dev`):

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

## Estrutura do projeto

```text
ats-check/
├── config/
│   ├── parsers.yaml        # Perfis de parser e matriz de regras ATS
│   └── weights.yaml        # Régua padrão de pesos da vaga e tecnologias
├── src/
│   ├── cli.py              # Interface CLI, validação e orquestração
│   ├── config_loader.py    # Leitura e normalização dos YAMLs
│   ├── parser.py           # Extração de PDF/DOCX/texto e normalização
│   ├── rules_engine.py     # Checklist ATS e notas por parser
│   ├── matcher.py          # Cálculo de aderência à vaga
│   ├── cargo_match.py      # Similaridade de cargo/título
│   ├── job_cv_input.py     # Extração estruturada de vaga e currículo
│   ├── match_metadata.py   # Metadados de vaga e candidato
│   ├── tech_vocab.py       # Vocabulário e normalização de tecnologias
│   ├── stopwords.py        # Stopwords PT/EN
│   ├── report.py           # Renderização Markdown, JSON e resumo terminal
│   ├── validation.py       # Validação de arquivos e parâmetros
│   └── exceptions.py       # Exceções de domínio
├── tests/                  # Suíte de testes automatizados e fixtures
├── Containerfile           # Empacotamento em container (experimental)
└── pyproject.toml          # Metadados e dependências do projeto
```

## Solução de problemas

- **`Erro: arquivo ... não encontrado` (exit 2):** confira o caminho informado e o diretório atual.
- **Erro de YAML (exit 2):** a mensagem indica o arquivo e a chave inválida; verifique a seção `criteria` e se os pesos de tecnologia estão entre `0` e `5`.
- **PDF protegido, corrompido ou escaneado:** PDFs protegidos/corrompidos encerram com exit `2` e mensagem descritiva; PDFs apenas de imagem geram alerta de legibilidade por não conterem camada de texto.
- **`--out` apontando para um diretório:** a CLI avisa em `stderr`, exibe o resumo no terminal e encerra com `0` sem gravar arquivo.

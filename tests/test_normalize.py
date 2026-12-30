"""Testes de normalização textual (F2.4 / US-2.4).

Cobertura do cenário Gherkin "Limpeza de espaços, quebras de linha e
padronização Unicode":

    * múltiplos espaços consecutivos -> um único espaço;
    * quebras de linha acidentadas no meio de frases -> unidas;
    * parágrafos, cabeçalhos de seção e itens de lista preservados;
    * NFKC com ligaduras de PDF e acentuação PT-BR intacta;
    * idempotência ``normalize_text(normalize_text(x)) == normalize_text(x)``;
    * textos reais extraídos de PDF (camada de texto).

Rodar com: ``python -m pytest tests/test_normalize.py -q``
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.parser import normalize_text


def _extract_pdf_text(path: Path) -> str:
    """Extrai o texto de todos os páginas de um PDF com pdfplumber."""
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


class WhitespaceNormalizationTests(unittest.TestCase):
    """Espaços, tabs, NBSP e linhas em branco."""

    def test_colapsa_espacos_consecutivos(self) -> None:
        self.assertEqual(
            normalize_text("Nome    Sobrenome\t\tCargo"),
            "Nome Sobrenome Cargo",
        )

    def test_colapsa_tabs_e_nbsp(self) -> None:
        self.assertEqual(normalize_text("A\t\tB\u00a0\u00a0C"), "A B C")

    def test_remove_espacos_de_borda_em_cada_linha(self) -> None:
        # Espaços/tabs de borda saem de cada linha, mas a estrutura é
        # preservada: itens de lista não são colados na linha anterior.
        # (Linhas adjacentes sem marcação e com minúscula inicial são
        # tratadas como frase continuada — ver test_junta_frase_quebrada_no_meio.)
        self.assertEqual(
            normalize_text("  - item um  \n\t- item dois\t "),
            "- item um\n- item dois",
        )
        # E textos separados por parágrafo não são unidos.
        self.assertEqual(
            normalize_text("  linha uma  \n\n\tlinha dois\t "),
            "linha uma\n\nlinha dois",
        )

    def test_collapsa_linhas_em_branco_estruturais(self) -> None:
        self.assertEqual(
            normalize_text("Parágrafo um\n\n\n\nParágrafo dois"),
            "Parágrafo um\n\nParágrafo dois",
        )

    def test_preserva_paragrafo_em_branco_no_meio(self) -> None:
        self.assertEqual(
            normalize_text("Primeira frase.\n\nSegunda frase."),
            "Primeira frase.\n\nSegunda frase.",
        )

    def test_remove_quebra_de_linha_final(self) -> None:
        self.assertEqual(normalize_text("Linha final\n"), "Linha final")

    def test_texto_vazio_e_so_espacos_retornam_string_vazia(self) -> None:
        self.assertEqual(normalize_text(""), "")
        self.assertEqual(normalize_text("   \n\t\n "), "")


class LineJoiningTests(unittest.TestCase):
    """Reconectividade de frases sem destruir estrutura."""

    def test_junta_frase_quebrada_no_meio(self) -> None:
        self.assertEqual(
            normalize_text("Primeira frase que continua\nna segunda linha."),
            "Primeira frase que continua na segunda linha.",
        )

    def test_junta_varias_linhas_continuas(self) -> None:
        self.assertEqual(
            normalize_text("Primeira linha\nsegunda linha\nterceira linha."),
            "Primeira linha segunda linha terceira linha.",
        )

    def test_nao_junta_paragrafos(self) -> None:
        self.assertEqual(
            normalize_text("Primeira frase.\n\nSegunda frase."),
            "Primeira frase.\n\nSegunda frase.",
        )

    def test_nao_junta_apos_ponto_de_frase(self) -> None:
        self.assertEqual(
            normalize_text("Fim da frase.\nContinuação com maiúscula."),
            "Fim da frase.\nContinuação com maiúscula.",
        )

    def test_preserva_cabecalho_em_caixa_alta(self) -> None:
        self.assertEqual(
            normalize_text("EXPERIÊNCIA\nPython, Django e AWS"),
            "EXPERIÊNCIA\nPython, Django e AWS",
        )

    def test_preserva_cabecalho_conhecido(self) -> None:
        self.assertEqual(
            normalize_text("Experiência\nPython, Django e AWS"),
            "Experiência\nPython, Django e AWS",
        )

    def test_preserva_cabecalho_com_dois_pontos(self) -> None:
        self.assertEqual(
            normalize_text("Requisitos:\nPython, Django e AWS"),
            "Requisitos:\nPython, Django e AWS",
        )

    def test_preserva_cabecalho_multi_palavras(self) -> None:
        self.assertEqual(
            normalize_text("Resumo profissional\ndesenvolvedor backend com 8 anos"),
            "Resumo profissional\ndesenvolvedor backend com 8 anos",
        )
        self.assertEqual(
            normalize_text("Habilidades técnicas\nPython, Django e AWS"),
            "Habilidades técnicas\nPython, Django e AWS",
        )
        self.assertEqual(
            normalize_text("Experiência profissional\ntrabalho em microservices"),
            "Experiência profissional\ntrabalho em microservices",
        )

    def test_preserva_itens_de_lista(self) -> None:
        text = "- Python\n- Django\n1. Java\na. Go\n• Rust"
        self.assertEqual(normalize_text(text), text)

    def test_nao_junta_continuacao_apos_item_de_lista(self) -> None:
        self.assertEqual(
            normalize_text("- Python\nlinguagem de programação"),
            "- Python\nlinguagem de programação",
        )

    def test_preserva_entrada_com_data(self) -> None:
        self.assertEqual(
            normalize_text("01/02/2020 – Descrição da função\ncontinuação da entrada"),
            "01/02/2020 – Descrição da função\ncontinuação da entrada",
        )

    def test_nao_junta_entradas_distintas(self) -> None:
        self.assertEqual(
            normalize_text("Formação em Ciências\nFormação em Engenharia"),
            "Formação em Ciências\nFormação em Engenharia",
        )

    def test_nao_junta_hifen_com_continuacao_em_maiuscula(self) -> None:
        # O "-" final é separador, não hifenização: juntaria "A" + "B".
        self.assertEqual(normalize_text("A-\nB"), "A-\nB")

    def test_preserva_hifen_separador_espacado(self) -> None:
        self.assertEqual(
            normalize_text("estado -\nmaringa"),
            "estado - maringa",
        )


class HyphenationTests(unittest.TestCase):
    """Hifenização de quebra de linha (ex.: PDF justificado)."""

    def test_junta_palavra_hifenizada(self) -> None:
        self.assertEqual(
            normalize_text("desenvolv-\nimento"),
            "desenvolvimento",
        )

    def test_junta_palavra_hifenizada_com_acento(self) -> None:
        # "microsserviços" quebrado pela linha cai em "micro-" + "sserviços".
        self.assertEqual(
            normalize_text("micro-\nsserviços"),
            "microsserviços",
        )

    def test_junta_hifenizarro_no_meio_de_paragrafo(self) -> None:
        self.assertEqual(
            normalize_text("transformação de\nprocessos manuais"),
            "transformação de processos manuais",
        )


class UnicodeNormalizationTests(unittest.TestCase):
    """NFKC, ligaduras, acentuação e caracteres invisíveis."""

    def test_resolve_ligaduras_de_pdf(self) -> None:
        self.assertEqual(normalize_text("ﬁle ﬂow"), "file flow")
        self.assertEqual(normalize_text("baﬄe"), "baffle")

    def test_preserva_acentos_pt_br(self) -> None:
        text = "Experiência em Python; Formação em Sistemas; órgão, coração, irmã"
        self.assertEqual(normalize_text(text), text)
        self.assertIn("Experiência", normalize_text(text))
        self.assertIn("Formação", normalize_text(text))

    def test_nfkc_compoes_caractere_decomposto(self) -> None:
        # "i" + acento agudo combinante -> "í" (NFKC compõe o caractere).
        # (O esperado antigo "Experiência" estava trocado: a entrada tem "i",
        # não "e" + circunflexo; NFKC correto produz "Experíncia".)
        self.assertEqual(normalize_text("Experi\u0301ncia"), "Experíncia")
        # E a forma pré-composta correta continua intacta.
        self.assertEqual(normalize_text("Experiência"), "Experiência")

    def test_nfkc_aplica_compatibilidade(self) -> None:
        self.assertEqual(normalize_text("x\u00b2"), "x2")
        self.assertEqual(normalize_text("㎏"), "kg")

    def test_remove_caracteres_invisiveis(self) -> None:
        self.assertEqual(normalize_text("co\u200bmercial"), "comercial")
        self.assertEqual(normalize_text("\ufeffExperiência"), "Experiência")

    def test_remove_soft_hyphen_no_meio_de_palavra(self) -> None:
        self.assertEqual(normalize_text("co\u00admercial"), "comercial")

    def test_unifica_varias_quebras_de_linha(self) -> None:
        self.assertEqual(
            normalize_text("Um\r\nDois\rTrês\u2028Quatro\u2029Cinco"),
            "Um\nDois\nTrês\nQuatro\nCinco",
        )

    def test_unifica_form_feed(self) -> None:
        self.assertEqual(normalize_text("Um\x0cDois"), "Um\nDois")

    def test_preserva_emoji_e_simbolos(self) -> None:
        self.assertEqual(normalize_text("Café ☕ Python → AWS"), "Café ☕ Python → AWS")


class IdempotenceTests(unittest.TestCase):
    """``normalize_text(normalize_text(x)) == normalize_text(x)``."""

    def test_idempotente_em_casos_representativos(self) -> None:
        cases = {
            "espacos": "Nome    Sobrenome\t\tCargo",
            "frase_quebrada": "Primeira frase\nque continua na segunda",
            "paragrafos": "Um\n\n\nDois",
            "cabecalho": "Resumo profissional\ndesenvolvedor backend",
            "lista": "- Python\n- Django\n1. Java",
            "data": "01/02/2020 – Descrição\ncontinuação",
            "hifenizacao": "desenvolv-\nimento",
            "ligaduras": "ﬁle ﬂow",
            "soft_hyphen": "co\u00admercial",
            "nbsp": "A\u00a0\u00a0B",
            "crlf": "Um\r\n\r\nDois\r\n",
            "mix": "Experiência   em\nPython\n\nFormação  em\nSistemas",
            "emoji": "Café ☕\nPython → AWS",
            # Recuo/indentação não pode mudar o resultado na 2a passagem.
            "lista_recuada": "  - item um  \n\t- item dois\t ",
        }
        for name, text in cases.items():
            with self.subTest(case=name):
                once = normalize_text(text)
                self.assertEqual(normalize_text(once), once)

    def test_idempotente_em_fuzz_deterministico(self) -> None:
        # Fuzz determinístico: seed, tokens e quantidade fixas, para que o
        # resultado seja o mesmo em qualquer máquina/execução.
        rng = random.Random(20261229)
        tokens = [
            "Experiência",
            "micro-",
            "sserviços",
            "a",
            "B",
            "  ",
            "\t",
            "\n",
            "\n\n",
            "ﬁ",
            "ﬂ",
            "\u00ad",
            "\u00a0",
            "☕",
            "-",
            ":",
            "1.",
            "Python",
            "Django",
        ]
        for i in range(500):
            text = "".join(rng.choice(tokens) for _ in range(rng.randint(2, 6)))
            with self.subTest(case=i, entrada=text):
                once = normalize_text(text)
                self.assertEqual(normalize_text(once), once)
                self.assertNotIn("  ", once)
                self.assertNotIn("\t", once)
                self.assertFalse(once.endswith("\n"))

    def test_idempotente_em_texto_real_de_pdf(self) -> None:
        raw = _extract_pdf_text(REPO_ROOT / "tests" / "fixtures" / "cv_text.pdf")
        once = normalize_text(raw)
        self.assertEqual(normalize_text(once), once)


class ContractTests(unittest.TestCase):
    """Contratos de tipo e comportamento de borda."""

    def test_nao_str_levanta_type_error(self) -> None:
        for value in (None, 123, b"bytes", ["lista"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                normalize_text(value)  # type: ignore[arg-type]

    def test_e_pura_e_deterministica(self) -> None:
        text = "Experiência   em\n\nPython\n\nFormação  em  Sistemas"
        first = normalize_text(text)
        second = normalize_text(text)
        self.assertEqual(first, second)
        self.assertEqual(text, "Experiência   em\n\nPython\n\nFormação  em  Sistemas")


class RealPdfTests(unittest.TestCase):
    """Normalização sobre texto real extraído de PDF (não mockado)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture = REPO_ROOT / "tests" / "fixtures" / "cv_text.pdf"
        cls.raw = _extract_pdf_text(cls.fixture)

    def test_fixture_pdf_tem_texto_selegavel(self) -> None:
        # O fixture precisa ter camada de texto (> 500 chars), senão o
        # teste de normalização não cobriria nada real.
        self.assertGreater(len(self.raw), 500)

    def test_normaliza_texto_real_de_pdf(self) -> None:
        normalized = normalize_text(self.raw)

        # Acentuação PT-BR preservada.
        self.assertIn("Currículo — João Carlos da Silva", normalized)
        self.assertIn("Desenvolvedor Backend Sênior", normalized)
        self.assertIn("Formação acadêmica", normalized)
        self.assertIn("Bacharelado em Sistemas de Informação", normalized)

        # Quebras de linha acidentadas no meio de frases unidas.
        self.assertIn(
            "serviços de nuvem e automação de pipelines de CI/CD",
            normalized,
        )
        self.assertIn(
            "transformação de processos manuais em automação",
            normalized,
        )
        self.assertIn(
            "plataforma de ingestão de eventos com Kafka",
            normalized,
        )

        # Sem espaços/tabs duplicados e sem quebra de linha final.
        self.assertNotIn("  ", normalized)
        self.assertNotIn("\t", normalized)
        self.assertFalse(normalized.endswith("\n"))

    def test_preserva_cabecalhos_e_paragrafos_no_pdf(self) -> None:
        normalized = normalize_text(self.raw)
        self.assertIn("Resumo profissional\nDesenvolvedor de software", normalized)
        self.assertIn("Experiência profissional\nSenior Backend Engineer", normalized)
        self.assertIn("Habilidades técnicas\nPython, Django", normalized)
        self.assertIn("Idiomas\nPortuguês (nativo)", normalized)

    def test_normalizacao_do_pdf_e_idempotente(self) -> None:
        once = normalize_text(self.raw)
        self.assertEqual(normalize_text(once), once)


if __name__ == "__main__":
    unittest.main()

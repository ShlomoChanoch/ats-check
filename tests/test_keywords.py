"""Testes da extração bilíngue de palavras-chave (F4.1 / US-4.1)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from matcher import KeywordMatch, extract_keyword_matches


def test_gherkin_pt_keywords_and_stopwords():
    result = extract_keyword_matches(
        "Kubernetes, CI/CD, Terraform, para, com, dos",
        "Kubernetes, CI/CD",
        "pt",
    )

    # Unigramas/bigramas: o tokenizador remove "para/com/dos" e gera
    # "Kubernetes CI/CD" (presente no CV) e "CI/CD Terraform" (ausente).
    assert result.matched_keywords == ("Kubernetes", "Kubernetes CI/CD", "CI/CD")
    assert result.missing_keywords == ("CI/CD Terraform", "Terraform")
    assert "Kubernetes" in result.matched
    assert "CI/CD" in result.matched
    assert "Terraform" in result.missing
    assert "para" not in result.matched_keywords
    assert "com" not in result.matched_keywords
    assert "dos" not in result.missing_keywords
    # Aliases do contrato (F4.1: matched/missing e matched_keywords/missing_keywords).
    assert result.matched == result.matched_keywords
    assert result.missing == result.missing_keywords
    assert isinstance(result, KeywordMatch)


def test_english_stopwords_removed():
    result = extract_keyword_matches(
        "Kubernetes CI/CD Terraform for with from",
        "Kubernetes CI/CD",
        "en",
    )

    assert result.matched_keywords == ("Kubernetes", "Kubernetes CI/CD", "CI/CD")
    assert result.missing_keywords == ("CI/CD Terraform", "Terraform")
    for stopword in ("for", "with", "from"):
        assert stopword not in result.matched_keywords
        assert stopword not in result.missing_keywords


def test_language_variants_and_aliases():
    job = "Kubernetes CI/CD Terraform"
    cv = "Kubernetes CI/CD"

    for lang in ("pt-BR", "pt", "portugues", "EN-US", "en", "english"):
        result = extract_keyword_matches(job, cv, lang)
        assert result.matched_keywords == ("Kubernetes", "Kubernetes CI/CD", "CI/CD")
        assert result.missing_keywords == ("CI/CD Terraform", "Terraform")


def test_technical_terms_preserved_with_punctuation():
    result = extract_keyword_matches(
        "C#, C++, .NET, Node.js, CI/CD, Go, R",
        "C++ .NET Node.js Go",
        "pt",
    )

    # Os termos não foram divididos em "C", "+", ".", "NET", etc.
    assert "C#" in result.missing_keywords
    assert "C++" in result.matched_keywords
    assert ".NET" in result.matched_keywords
    assert "Node.js" in result.matched_keywords
    assert "CI/CD" in result.missing_keywords
    assert "Go" in result.matched_keywords
    assert "R" in result.missing_keywords
    for keyword in (*result.matched_keywords, *result.missing_keywords):
        assert keyword not in {"C", "C+", "+", ".", "NET", "Node", "js", "CI", "CD"}


def test_bigrams_and_order():
    result = extract_keyword_matches(
        "machine learning kubernetes terraform",
        "machine learning devops",
        "en",
    )

    assert result.matched_keywords == (
        "machine",
        "machine learning",
        "learning",
    )
    assert result.missing_keywords == (
        "learning kubernetes",
        "kubernetes",
        "kubernetes terraform",
        "terraform",
    )


def test_stopwords_removed_before_bigrams():
    result = extract_keyword_matches(
        "machine learning para terraform",
        "machine learning",
        "pt",
    )

    # "para" é stopword PT: remove-se antes de gerar bigramas.
    assert "machine learning para" not in result.matched_keywords
    assert "machine learning para" not in result.missing_keywords
    assert "machine learning" in result.matched_keywords
    assert "learning terraform" in result.missing_keywords
    assert "terraform" in result.missing_keywords


def test_matching_is_case_and_accent_insensitive():
    result = extract_keyword_matches(
        "KUBERNETES Conceito",
        "kubernetes conceito",
        "pt",
    )

    # A saída preserva a grafia da vaga; a comparação é normalizada.
    assert result.matched_keywords == (
        "KUBERNETES",
        "KUBERNETES Conceito",
        "Conceito",
    )


def test_empty_and_no_intersection():
    empty = extract_keyword_matches("", "", "pt")
    assert empty.matched_keywords == ()
    assert empty.missing_keywords == ()

    only_stopwords = extract_keyword_matches("para com dos", "terraform", "pt")
    assert only_stopwords.matched_keywords == ()
    assert only_stopwords.missing_keywords == ()

    no_overlap = extract_keyword_matches("terraform", "kubernetes", "pt")
    assert no_overlap.matched_keywords == ()
    assert no_overlap.missing_keywords == ("terraform",)


def test_invalid_lang_raises():
    with pytest.raises(ValueError):
        extract_keyword_matches("kubernetes", "kubernetes", "es")
    with pytest.raises(TypeError):
        extract_keyword_matches("kubernetes", "kubernetes", 123)  # type: ignore[arg-type]


def test_none_texts_are_empty():
    result = extract_keyword_matches(None, None, "pt")  # type: ignore[arg-type]
    assert result.matched_keywords == ()
    assert result.missing_keywords == ()


def test_no_runtime_nltk_download(monkeypatch):
    # As stopwords são embutidas; o módulo não importa nltk em runtime.
    monkeypatch.setitem(sys.modules, "nltk", None)
    result = extract_keyword_matches("Kubernetes CI/CD", "Kubernetes CI/CD", "pt")
    assert result.matched_keywords == ("Kubernetes", "Kubernetes CI/CD", "CI/CD")

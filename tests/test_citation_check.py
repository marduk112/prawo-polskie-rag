"""Krok 149: ostrzeżenie o przywołanych artykułach, których nie było w wyszukanych fragmentach."""

import pytest

from prompt import CITATION_NOTICE_PREFIX, citation_notice, citations_outside_context


def test_article_from_retrieved_fragment_is_fine():
    assert citations_outside_context("Zgodnie z art. 154 § 1 pkt 2 KP...", ["154"], "") == []


def test_missing_article_is_reported_once_in_answer_spelling():
    answer = "Art. 188 KP daje 2 dni. Zob. też art. 188 § 2 oraz artykułu 45."
    assert citations_outside_context(answer, ["154"], "") == ["188", "45"]


@pytest.mark.parametrize("written", ["art. 22¹", "art. 22(1)", "art. 22^1", "art. 221", "Art.22¹"])
def test_superscript_spellings_match_index_label(written):
    assert citations_outside_context(f"Wynika to z {written}.", ["22¹"], "") == []


def test_letter_suffix_is_part_of_the_number():
    assert citations_outside_context("art. 43e", ["43"], "") == ["43e"]
    assert citations_outside_context("art. 491¹¹a", ["491¹¹a"], "") == []


def test_reference_lists_inside_fragments_count_as_present():
    context = "Przepisy art. 33, 34 i 35 oraz art. 43a–43c stosuje się odpowiednio."
    answer = "Por. art. 34, art. 35, art. 43a i art. 43c."
    assert citations_outside_context(answer, ["27"], context) == []
    assert citations_outside_context("art. 36", ["27"], context) == ["36"]


def test_other_numbers_in_fragments_do_not_count():
    context = "Termin wynosi 14 dni (art. 30 ust. 5)."
    assert citations_outside_context("art. 14 i art. 5", ["30"], context) == ["14", "5"]


def result(article, text):
    return {"article": article, "text": text, "chunk_text": text, "act_title": "Ustawa", "source_url": "u"}


def test_notice_lists_outside_articles_and_is_empty_when_all_match():
    results = [result("154", "Art. 154. Urlop. Przepis art. 155 stosuje się.")]
    assert citation_notice("art. 154 i art. 155", results) == ""
    assert citation_notice("art. 155", results) == ""
    notice = citation_notice("art. 188", results)
    assert notice.startswith(CITATION_NOTICE_PREFIX) and "art. 188." in notice


def test_uploaded_file_references_count_as_present():
    file_results = [{"source_file": "umowa.pdf", "text": "Na podstawie art. 29 Kodeksu pracy."}]
    assert citation_notice("art. 29", [result("154", "Urlop.")], file_results) == ""

"""Krok 164: brzmienia "[stare] <nowe>" z datą wejścia w życie z adnotacji na marginesie."""

import download_acts as da
import dated_wording as dw

VAT = (
    "Art. 41. 1. Stawka podatku wynosi 22 %.\n"
    "14h. Przepisy stosuje się odpowiednio.\n"
    "<14i. Do różnicy w wartości kaucji stosuje się stawkę.>\n"
    "15. (uchylony)\n"
    "Dodany ust. 14i w\nart. 41 wejdzie w\nżycie z dn.\n1.12.2026 r. (Dz.\nU. z 2026 r. poz.\n1270).\n"
)


def test_annotation_date_and_article():
    [a] = dw.parse_annotations(VAT)
    assert a.date == "2026-12-01"
    assert a.articles == (("41", "41"),)


def test_conjunction_after_number_is_not_a_letter_suffix():
    [a] = dw.parse_annotations(
        "Dodany § 2 w art. 138 i nowe brzmienie zd. drugiego w § 1 w art. 139 wejdzie w życie z dn. 1.10.2029 r."
    )
    assert a.articles == (("138", "138"), ("139", "139"))


def test_date_from_announcement_stays_unknown():
    [a] = dw.parse_annotations(
        "Zmiana w art. 5 wejdzie w życie z dniem określonym w komunikacie, o którym mowa w art. 17 ustawy."
    )
    assert a.date is None


def test_new_wording_appears_from_its_date():
    assert da.change_dates(VAT) == ["2026-12-01"]
    assert "14i. Do różnicy" not in da.strip_not_yet_in_force_text(VAT)
    assert "14i. Do różnicy" not in da.strip_not_yet_in_force_text(VAT, "2026-11-30")
    assert "14i. Do różnicy" in da.strip_not_yet_in_force_text(VAT, "2026-12-01")


def test_replacement_drops_old_wording_from_its_date():
    text = (
        "Art. 5. [1. Stare brzmienie ustępu.]\n<1. Nowe brzmienie ustępu.>\n"
        "Nowe brzmienie ust. 1 w art. 5 wejdzie w życie z dn. 1.01.2027 r.\n"
    )
    before = da.strip_not_yet_in_force_text(text, "2026-12-31")
    after = da.strip_not_yet_in_force_text(text, "2027-01-01")
    assert "Stare" in before and "Nowe brzmienie ustępu" not in before
    assert "Stare" not in after and "Nowe brzmienie ustępu" in after


def test_two_dates_in_one_article_are_told_apart_by_unit():
    text = (
        "Art. 5. 1. Treść.\n<2. Drugi.>\n<3. Trzeci.>\n"
        "Dodany ust. 2 w art. 5 wejdzie w życie z dn. 1.01.2027 r.\n"
        "Dodany ust. 3 w art. 5 wejdzie w życie z dn. 1.07.2028 r.\n"
    )
    middle = da.strip_not_yet_in_force_text(text, "2027-06-01")
    assert "2. Drugi." in middle and "3. Trzeci." not in middle


def test_formula_in_square_brackets_stays():
    text = "Art. 7. Wzór [(P - Po) - (K - Am)] wynosi tyle.\nZmiana w art. 7 wejdzie w życie z dn. 1.01.2027 r.\n"
    assert "(P - Po) - (K - Am)" in da.strip_not_yet_in_force_text(text, "2028-01-01")


def test_lone_square_brackets_next_to_an_addition_only_annotation_stay():
    text = "Art. 7. Kwota [proszę wpisać] i zwykły [dopisek].\nDodany ust. 2 w art. 7 wejdzie w życie z dn. 1.01.2027 r.\n"
    out = da.strip_not_yet_in_force_text(text, "2028-01-01")
    assert "proszę wpisać" in out and "dopisek" in out


def test_repealed_article_disappears_from_its_date():
    text = "[Art. 8. Uchylany przepis obowiązuje.]\nArt. 9. Zostaje.\nPrzepis uchylający art. 8 wejdzie w życie z dn. 1.01.2027 r.\n"
    assert "Uchylany" in da.strip_not_yet_in_force_text(text, "2026-12-31")
    assert "Uchylany" not in da.strip_not_yet_in_force_text(text, "2027-01-01")


def test_header_after_space_stays_at_line_start():
    text = "Art. 1. A.\n< Art. 1a. Nowy.>\nDodany art. 1a wejdzie w życie z dn. 1.01.2027 r.\n"
    assert "\nArt. 1a. Nowy." in da.strip_not_yet_in_force_text(text, "2027-01-01")


def test_pair_containing_replacement_is_a_lost_closing_bracket():
    """CEIDG art. 32a: zgubione ">" parowało "<" z dalekim obcym i wycinało obowiązujące artykuły."""
    text = "<Art. 32a. Przyszły.\nArt. 33. Obowiązuje.\nArt. 43. [1. Stary.] <1. Nowy.>\nArt. 49. Koniec.>\n"
    out = da.strip_not_yet_in_force_text(text)
    assert "Art. 33. Obowiązuje." in out and "1. Stary." in out
    assert "Przyszły" not in out


def test_merge_dated_versions():
    old = [{"article": "1", "text": "Art. 1. A"}, {"article": "2", "text": "Art. 2. stare"}]
    new = [
        {"article": "1", "text": "Art. 1. A"},
        {"article": "2", "text": "Art. 2. nowe"},
        {"article": "2a", "text": "Art. 2a. dodany"},
    ]
    merged = da.merge_dated_versions([None, "2027-01-01"], [old, new])
    assert merged == [
        {"article": "1", "text": "Art. 1. A"},
        {"article": "2", "text": "Art. 2. stare", "valid_from": None, "valid_to": "2027-01-01"},
        {"article": "2", "text": "Art. 2. nowe", "valid_from": "2027-01-01", "valid_to": None},
        {"article": "2a", "text": "Art. 2a. dodany", "valid_from": "2027-01-01", "valid_to": None},
    ]
    assert [da._version_suffix(a) for a in merged] == ["", "@przed_2027-01-01", "@zmiana_2027-01-01", "@zmiana_2027-01-01"]

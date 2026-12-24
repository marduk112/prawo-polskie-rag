"""Daty wejścia w życie dla bloków "[stare brzmienie] <nowe brzmienie>" w tekście ujednoliconym.

Kancelaria Sejmu oznacza nawiasami ostrymi prawo uchwalone, a kwadratowymi brzmienie, które ono
zastąpi -- i zostawia oba w PDF-ie także PO dacie wejścia w życie. Sama data stoi w adnotacji na
marginesie ("Dodany ust. 14i w art. 41 wejdzie w życie z dn. 1.12.2026 r. (Dz. U. ...)"), którą
pypdf dokleja zwykle na końcu strony. Tu: odczyt adnotacji i przypisanie dat do bloków (PURE, na
tekście sprzed `strip_not_yet_in_force_text`).

Zasada bezpieczeństwa: blok bez pewnej daty nie dostaje żadnej, czyli zostaje jak dotąd
(obowiązuje "[ ]", "< >" wycięte)."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")

ENTRY_RE = re.compile(r"wejd(?:zie|ą)\s+w\s+życie\s+(?=z\s+d)")
DATE_RE = re.compile(r"z\s+(?:dn\s?\.|dniem)\s*([\d\s]{1,3}\.[\d\s]{2,4}\.[\d\s]{4,6})")
WORD_DATE_RE = re.compile(r"z\s+dniem\s+1\s+stycznia\s+(\d{4})")
UNKNOWN_DATE_RE = re.compile(r"z\s+(?:dn\s?\.|dniem)\s*\.?\s*określonym")
LOOKBACK = 220
DESC_START_RE = re.compile(r"Nowe\s+brzm|Now[aey]\s|Dodan|Uchylon|Przepisy?\s+uchyl|Zmian|Skreślon|Uchylenie|Oznaczenie|Ozn\.")
DESC_START_FALLBACK_RE = re.compile(r"Ust\.\s|Art\.\s|§\s\d")
# adnotacja, po której samotny "[...]" (bez zastępującego "< >") może zniknąć
REMOVAL_RE = re.compile(r"uchyl|skreśl|zmian|nowe\s+brzm", re.I)
# ... ale nie wzór ("(P – Po) – (K – Am)") ani pole formularza do wypełnienia
PROSE_RE = re.compile(r"[a-ząćęłńóśźż]{4}")
PLACEHOLDER_RE = re.compile(r"proszę|niepotrzebne|w tym miejscu")

# numer jednostki w adnotacji: pypdf rozbija cyfry i litery spacjami ("art. 1 5a", "art. 33 a"),
# ale " i ", " w ", " z " po numerze to spójnik/przyimek, nie litera
_NUM = r"\d(?:[\d\[\]⁰¹²³⁴⁵⁶⁷⁸⁹]|\s(?=[\d\[]))*(?:(?!\s(?:i|w|z|o)\b)\s?[a-z]{1,3}(?![a-ząćęłńóśźż]))?"
_LIST = rf"({_NUM})((?:\s*(?:,|\boraz\b|\bi\b|[–-])\s*{_NUM})*)"
ARTICLE_REF_RE = re.compile(rf"(?i:art)[.,]\s*(?:art\.\s*)?\(?{_LIST}")
ARTICLE_UNIT_RES = {
    "ust": re.compile(rf"ust\.\s*{_LIST}"),
    "par": re.compile(rf"§\s*{_LIST}"),
    "pkt": re.compile(rf"pkt\s*{_LIST}"),
}
LETTER_REF_RE = re.compile(r"lit\.\s*([a-z]{1,3})\b(?:\s*(?:,|i|oraz|[–-])\s*([a-z]{1,3})\b)?")
ANNEX_REF_RE = re.compile(r"zał\.\s*nr\s*(\d+)(?:\s*(?:i|,|[–-])\s*(\d+))?")

ARTICLE_HEADER_RE = re.compile(
    r"(?m)^[\[<]?\s?Art\.\s*(\d+(?:\s?\[\w+\])?[a-z]{0,3}[⁰¹²³⁴⁵⁶⁷⁸⁹]{0,2})\s?\."
)
ANNEX_HEADER_RE = re.compile(r"(?m)^[\[<]?Za\S{1,3}cznik(?:i)? nr (\d+)")
SUPERSCRIPT_BRACKET_RE = re.compile(r"\d+[a-z]{0,3}")
# ile znaków za blokiem szukać adnotacji, która nie nazywa artykułu (mniej więcej strona)
SAME_PAGE_CHARS = 6000


def normalize_number(raw: str) -> str:
    return re.sub(r"[\s\[\]]", "", raw.translate(_SUPERSCRIPTS))


def _number_key(label: str) -> tuple[int, str]:
    m = re.match(r"(\d+)([a-z]*)", label)
    return (int(m.group(1)), m.group(2)) if m else (0, label)


def _ranges(first: str, rest: str) -> list[tuple[str, str]]:
    """"5", ", 6 i 8–10" -> [("5","5"), ("6","6"), ("8","10")]."""
    out = [(normalize_number(first), normalize_number(first))]
    for sep, number in re.findall(rf"\s*(,|oraz|i|[–-])\s*({_NUM})", rest):
        number = normalize_number(number)
        if sep in ("–", "-"):
            out[-1] = (out[-1][0], number)
        else:
            out.append((number, number))
    return out


def _in_ranges(label: str, ranges: list[tuple[str, str]]) -> bool:
    return any(_number_key(lo) <= _number_key(label) <= _number_key(hi) for lo, hi in ranges)


@dataclass(frozen=True)
class Annotation:
    pos: int
    date: str | None  # ISO; None = data nieznana ("z dniem określonym w komunikacie")
    text: str
    articles: tuple = ()
    annexes: tuple = ()
    units: dict = field(default_factory=dict, hash=False)  # poziom -> [(od, do)]

    @property
    def removes(self) -> bool:
        return bool(REMOVAL_RE.search(self.text))


def parse_annotations(text: str) -> list[Annotation]:
    found = []
    for m in ENTRY_RE.finditer(text):
        pre = text[max(0, m.start() - LOOKBACK) : m.start()]
        starts = [s.start() for s in DESC_START_RE.finditer(pre)] or [
            s.start() for s in DESC_START_FALLBACK_RE.finditer(pre)
        ]
        desc = " ".join((pre[starts[-1] :] if starts else pre[-80:]).split())
        tail = " ".join(text[m.end() : m.end() + 60].split())
        date = None
        numeric, words = DATE_RE.match(text, m.end()), WORD_DATE_RE.match(tail)
        if numeric:
            day, month, year = re.sub(r"\s", "", numeric.group(1)).split(".")[:3]
            date = f"{year[:4]}-{int(month):02d}-{int(day):02d}"
        elif words:
            date = f"{words.group(1)}-01-01"
        elif not UNKNOWN_DATE_RE.match(tail):
            continue
        articles = tuple(r for a in ARTICLE_REF_RE.finditer(desc) for r in _ranges(a.group(1), a.group(2)))
        annexes = tuple(n for a in ANNEX_REF_RE.finditer(desc) for n in a.groups() if n)
        units = {
            level: [r for u in regex.finditer(desc) for r in _ranges(u.group(1), u.group(2))]
            for level, regex in ARTICLE_UNIT_RES.items()
        }
        units["lit"] = [(x, x) for u in LETTER_REF_RE.finditer(desc) for x in u.groups() if x]
        units = {level: values for level, values in units.items() if values}
        found.append(Annotation(m.start(), date, desc, articles, annexes, units))
    return found


@dataclass
class Block:
    kind: str  # "new" = "< >", "old" = "[ ]"
    start: int  # pozycja nawiasu otwierającego
    end: int  # pozycja ZA blokiem
    date: str | None = None
    removal: bool = False  # datę dała adnotacja o zmianie, która może coś usuwać (nie samo "Dodany")


def find_blocks(text: str, angle_pairs: list[tuple[int, int]], unclosed_ends: dict[int, int]) -> list[Block]:
    """Bloki "< >" (pary i domknięte regułami) oraz "[ ]" poza indeksami górnymi "22[1]"."""
    blocks = [Block("new", a, b + 1) for a, b in angle_pairs]
    blocks += [Block("new", a, b) for a, b in unclosed_ends.items()]
    stack: list[int] = []
    for i, ch in enumerate(text):
        if ch == "[":
            stack.append(i)
        elif ch == "]" and stack:
            start = stack.pop()
            if not SUPERSCRIPT_BRACKET_RE.fullmatch(text[start + 1 : i]):
                blocks.append(Block("old", start, i + 1))
    return sorted(blocks, key=lambda b: (b.start, b.end))


UNIT_AT_START_RE = re.compile(r"\s*[\[<]?\s*(?:(§)\s*)?(\d+[¹²³⁴⁵⁶⁷⁸⁹⁰]*[a-z]*)([.)])\s|\s*([a-z]{1,3})\)\s")
PARAGRAPH_RE = re.compile(r"(?m)(?:^|\s)[\[<]?§\s*(\d+[¹²³⁴⁵⁶⁷⁸⁹⁰]*[a-z]*)\.\s")
SECTION_RE = re.compile(r"(?m)(?:^|Art\.\s*\S+\s)[\[<]?(\d+[a-z]*)\.\s")
POINT_RE = re.compile(r"(?m)^[\[<]?(\d+[a-z]*)\)\s")
LETTER_RE = re.compile(r"(?m)^[\[<]?([a-z]{1,3})\)\s")


def _unit_chain(context: str, body: str) -> dict[str, str]:
    """Jednostki redakcyjne, w których leży blok: z tekstu artykułu przed blokiem i z jego
    pierwszego wiersza. Nowsza jednostka wyższego rzędu kasuje niższe."""
    head = UNIT_AT_START_RE.match(body)
    text = context + (body[: head.end()] if head else "")
    marks = []
    for level, regex in (("ust", SECTION_RE), ("par", PARAGRAPH_RE), ("pkt", POINT_RE), ("lit", LETTER_RE)):
        marks += [(m.start(1), level, normalize_number(m.group(1))) for m in regex.finditer(text)]
    order = {"ust": 0, "par": 0, "pkt": 1, "lit": 2}
    chain: dict[str, str] = {}
    for _pos, level, value in sorted(marks):
        for other in [k for k in chain if order[k] > order[level]]:
            del chain[other]
        chain[level] = value
    return chain


def _narrow(candidates: list[Annotation], chain: dict[str, str]) -> list[Annotation]:
    """Z kilku dat w jednym artykule zostawia adnotacje zgodne z jednostką bloku, najdokładniejsze."""
    scored = []
    for a in candidates:
        # zmiana dotycząca WYŁĄCZNIE punktu/litery nie może być blokiem, który w żadnym nie leży
        if a.units and set(a.units) <= {"pkt", "lit"} and not (set(chain) & {"pkt", "lit"}):
            continue
        hits = 0
        for level, ranges in a.units.items():
            if level not in chain:
                continue
            if not _in_ranges(chain[level], ranges):
                break
            hits += 1
        else:
            scored.append((hits, a))
    best = max((h for h, _ in scored), default=0)
    return [a for h, a in scored if h == best]


def _single_date(candidates: list[Annotation]) -> tuple[bool, str | None]:
    dates = {a.date for a in candidates}
    return (True, next(iter(dates))) if len(dates) == 1 else (False, None)


def date_blocks(text: str, blocks: list[Block]) -> list[Block]:
    """Uzupełnia `date` i `repeal` bloków; bez pewnego dopasowania zostaje None."""
    annotations = parse_annotations(text)
    if not annotations:
        return blocks
    headers = [(m.start(), normalize_number(m.group(1))) for m in ARTICLE_HEADER_RE.finditer(text)]
    positions = [p for p, _ in headers]
    annexes = [(m.start(), m.group(1)) for m in ANNEX_HEADER_RE.finditer(text)]

    for block in blocks:
        body = text[block.start + 1 : block.end - 1]
        i = bisect.bisect_right(positions, block.start) - 1
        keys = [] if re.match(r"\s*Art\.", body) or i < 0 else [headers[i][1]]
        keys += [k for p, k in headers if block.start <= p < block.end]
        annex = None
        if annexes and block.start >= annexes[0][0] - 1:
            earlier = [n for p, n in annexes if p <= block.start + 1]
            annex = earlier[-1] if earlier else None
        if annex:
            candidates = [a for a in annotations if annex in a.annexes]
        else:
            candidates = [a for a in annotations if any(_in_ranges(k, list(a.articles)) for k in keys)]
        chain = _unit_chain(text[positions[i] : block.start] if i >= 0 else "", body)
        unnamed = not candidates
        sure, date = _single_date(candidates)
        if not sure and candidates:
            candidates = _narrow(candidates, chain)
            sure, date = _single_date(candidates)
        if unnamed:
            # adnotacja bez numeru artykułu ("Ust. 1 i 4", "Dodany rozdział 11"): pierwsza za blokiem,
            # na tej samej stronie, i tylko jeśli nazywa jednostkę bloku albo rozdział
            nearby = [
                a for a in annotations
                if not a.articles and not a.annexes and block.start <= a.pos <= block.end + SAME_PAGE_CHARS
            ]
            if nearby:
                a = nearby[0]
                unit_match = any(level in chain and _in_ranges(chain[level], r) for level, r in a.units.items())
                if unit_match or ("rozdz" in a.text and re.match(r"\s*(?:Rozdział|Art\.)", body)):
                    candidates, sure, date = [a], True, a.date
        if sure:
            block.date = date
            block.removal = any(a.removes for a in candidates)

    _share_dates_with_partners(text, blocks)
    return blocks


def adjacent(text: str, first: Block, second: Block) -> bool:
    return first.end <= second.start and not text[first.end : second.start].strip()


def _share_dates_with_partners(text: str, blocks: list[Block]) -> None:
    """"[stare] <nowe>" to jedna zmiana: blok bez daty bierze ją od sąsiada drugiego rodzaju
    (w ciągu kilku bloków data przechodzi dalej, stąd pętla do skutku)."""
    changed = True
    while changed:
        changed = False
        for first, second in zip(blocks, blocks[1:]):
            if first.kind == second.kind or not adjacent(text, first, second):
                continue
            for target, source in ((first, second), (second, first)):
                if target.date is None and source.date is not None:
                    target.date, target.removal, changed = source.date, source.removal, True


def droppable_old(text: str, blocks: list[Block]) -> set[int]:
    """Początki bloków "[ ]", które wolno USUNĄĆ po ich dacie: zastąpione przez sąsiedni "< >" z tą
    samą datą (ciąg "[3..] [4..] <3..>" liczy się razem) albo samotne przy adnotacji o uchyleniu,
    skreśleniu, zmianie lub nowym brzmieniu -- o ile to proza, nie wzór ani pole formularza."""
    result = set()
    for block in blocks:
        if block.kind == "old" and block.date and block.removal:
            body = text[block.start + 1 : block.end - 1]
            if PROSE_RE.search(body) and not PLACEHOLDER_RE.search(body):
                result.add(block.start)
    for ordered in (blocks, blocks[::-1]):
        partner_date, previous = None, None
        for block in ordered:
            touching = previous is not None and (
                adjacent(text, previous, block) or adjacent(text, block, previous)
            )
            if not touching:
                partner_date = None
            if block.kind == "new":
                partner_date = block.date
            elif block.date and block.date == partner_date:
                result.add(block.start)
            previous = block
    return result

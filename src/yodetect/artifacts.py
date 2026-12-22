"""The character scan: facts about the file, not judgements about the writing.

Hidden characters (zero-width spaces, direction marks, tag characters) and look-alike letters from another alphabet
sitting inside an English word (a Cyrillic "е" in "delve") can come from copying through other tools, or from
deliberate attempts to hide text from a checker. The scan lists them with their position. It never feeds the score.
`clean()` removes them so that every word rule sees the real word.

Idea and approach adapted from SignsOfAI (MIT, Pedro Hernandez / PeopleWorks); the tables here are written fresh.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple

# Non-Latin letters that read as Latin ones (Cyrillic and Greek are what substitution tools use).
LOOKALIKES: Dict[str, str] = {
    **{c: l for c, l in zip("аеорсхуіјѕԁһ", "aeopcxyijsdh")},
    **{c: l for c, l in zip("АВЕКМНОРСТХІЈЅ", "ABEKMHOPCTXIJS")},
    **{c: l for c, l in zip("ονρι", "ovpi")},
    **{c: l for c, l in zip("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧ", "ABEZHIKMNOPTYX")},
}
_ZERO_WIDTH = {0x200B, 0x200C, 0x200D, 0x2060, 0x2061, 0x2062, 0x2063, 0x2064, 0xFEFF, 0x180E, 0x034F}
_UNUSUAL_SPACE = {0x00A0, 0x202F, 0x205F, 0x3000, 0x1680} | set(range(0x2000, 0x200B))


def _kind(cp: int) -> str:
    if cp in _ZERO_WIDTH:
        return "invisible"
    if cp in (0x200E, 0x200F) or 0x202A <= cp <= 0x202E or 0x2066 <= cp <= 0x2069:
        return "direction_control"
    if 0xE0000 <= cp <= 0xE007F:
        return "tag_character"
    if 0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF:
        return "variation_selector"
    if cp == 0x00AD:
        return "soft_hyphen"
    if 0xE000 <= cp <= 0xF8FF or 0xF0000 <= cp <= 0xFFFFD:
        return "private_use"
    if cp in _UNUSUAL_SPACE:
        return "unusual_space"
    return ""


def _joiner_is_spelling(prev: str) -> bool:
    """A zero-width joiner after a non-Latin letter or mark (Devanagari, Arabic, Bengali...) is ordinary spelling."""
    return bool(prev) and unicodedata.category(prev)[0] in "LM" and not _is_latin(prev)


def _is_latin(ch: str) -> bool:
    o = ord(ch)
    return ch.isalpha() and (o < 0x250 or 0x1E00 <= o <= 0x1EFF)


@dataclass
class Artifact:
    kind: str
    count: int = 0
    examples: List[str] = field(default_factory=list)      # "line 3, column 14: U+200B"


@dataclass
class ArtifactReport:
    items: List[Artifact] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(i.count for i in self.items)

    def to_dict(self) -> Dict:
        return {"total": self.total, "items": [asdict(i) for i in self.items]}


_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def scan(text: str) -> ArtifactReport:
    found: Dict[str, Artifact] = {}

    def add(kind: str, where: str) -> None:
        a = found.setdefault(kind, Artifact(kind))
        a.count += 1
        if len(a.examples) < 5:
            a.examples.append(where)

    line, col, prev = 1, 0, ""
    for ch in text or "":
        col += 1
        if ch == "\n":
            line, col = line + 1, 0
            continue
        k = _kind(ord(ch))
        if k and not (ord(ch) in (0x200C, 0x200D) and _joiner_is_spelling(prev)):   # joiners are ordinary spelling in Indic and Arabic scripts
            add(k, f"line {line}, column {col}: U+{ord(ch):04X}")
        prev = ch
    # look-alikes only count inside a word that also holds real Latin letters
    pos_line, pos_start = 1, 0
    for m in _WORD.finditer(text or ""):
        w = m.group(0)
        if any(c in LOOKALIKES for c in w) and any(_is_latin(c) for c in w):
            ln = (text or "").count("\n", 0, m.start()) + 1
            cl = m.start() - ((text or "").rfind("\n", 0, m.start()) + 1) + 1
            for off, c in enumerate(w):
                if c in LOOKALIKES:
                    add("lookalike_letter", f"line {ln}, column {cl + off}: U+{ord(c):04X} inside “{w}”")
    return ArtifactReport(sorted(found.values(), key=lambda a: -a.count))


def clean(text: str) -> str:
    """The text with hidden characters removed, unusual spaces made ordinary, and look-alike letters inside
    mixed-script words restored to Latin."""
    out: List[str] = []
    prev = ""
    for ch in text or "":
        k = _kind(ord(ch))
        if k == "unusual_space":
            out.append(" ")
        elif k and not (ord(ch) in (0x200C, 0x200D) and _joiner_is_spelling(prev)):
            pass
        else:
            out.append(ch)
        prev = ch
    t = "".join(out)

    def fix(m: "re.Match[str]") -> str:
        w = m.group(0)
        if any(c in LOOKALIKES for c in w) and any(_is_latin(c) for c in w):
            return "".join(LOOKALIKES.get(c, c) for c in w)
        return w

    return _WORD.sub(fix, t)

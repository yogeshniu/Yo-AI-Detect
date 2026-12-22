"""Small text tools: words, sentences, paragraphs and writing script. Standard library only."""
from __future__ import annotations

import re
from typing import Dict, List

_WORD = re.compile(r"[A-Za-z]+(?:['\u2019\-][A-Za-z]+)*|\d+(?:[.,]\d+)*|[\u0900-\u097F]+|[\u4E00-\u9FFF]")
_ABBREV = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|Fig|Figs|Eq|No|Vol|al|approx|Inc|Ltd|Co|cf|ca)\.|"
    r"\b(?:e\.g|i\.e|U\.S|U\.K|a\.m|p\.m)\.",
    re.IGNORECASE,
)
_DOT = "\u0001"
_SENTENCE_END = re.compile(r"(?<=[.!?\u0964\u3002\uFF01\uFF1F])[\"')\]\u201D\u2019]*\s+(?=[\"'(\[\u201C\u2018]*[A-Z0-9\u0900-\u097F])")


def words(text: str) -> List[str]:
    """Lower-cased words. Numbers count as words; Devanagari and Chinese characters are kept."""
    return [w.lower() for w in _WORD.findall(text or "")]


def sentences(text: str) -> List[str]:
    """Split into sentences. Common abbreviations and decimal numbers do not end a sentence."""
    out: List[str] = []
    for block in re.split(r"\n+", text or ""):
        block = block.strip()
        if not block:
            continue
        protected = _ABBREV.sub(lambda m: m.group(0).replace(".", _DOT), block)
        protected = re.sub(r"(?<=\d)\.(?=\d)", _DOT, protected)
        for part in _SENTENCE_END.split(protected):
            part = part.replace(_DOT, ".").strip()
            if part:
                out.append(part)
    return out


def paragraphs(text: str) -> List[str]:
    """Paragraphs are separated by blank lines. A text with no blank lines is one paragraph per line
    when the lines are long, otherwise a single paragraph."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    blocks = [re.sub(r"\s+", " ", b).strip() for b in re.split(r"\n\s*\n", text)]
    blocks = [b for b in blocks if b]
    if len(blocks) == 1:
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if len(lines) > 1 and all(len(words(ln)) >= 25 for ln in lines):
            return lines
    return blocks


def script_shares(text: str) -> Dict[str, float]:
    """Share of letters in each writing script: latin, devanagari, cjk, other."""
    counts = {"latin": 0, "devanagari": 0, "cjk": 0, "other": 0}
    for ch in text or "":
        if not ch.isalpha():
            continue
        o = ord(ch)
        if o < 0x250 or 0x1E00 <= o <= 0x1EFF:
            counts["latin"] += 1
        elif 0x0900 <= o <= 0x097F:
            counts["devanagari"] += 1
        elif 0x4E00 <= o <= 0x9FFF or 0x3040 <= o <= 0x30FF or 0xAC00 <= o <= 0xD7AF:
            counts["cjk"] += 1
        else:
            counts["other"] += 1
    total = sum(counts.values())
    return {k: (v / total if total else 0.0) for k, v in counts.items()}

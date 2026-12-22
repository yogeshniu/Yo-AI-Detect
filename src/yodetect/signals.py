"""The signals engine: a catalogue of AI-writing "tells", each shown with its evidence and a fix.

The method follows SignsOfAI (MIT, Pedro Hernandez / PeopleWorks): weighted word and phrase rules scored by their density per
100 words, sentence rhythm ("burstiness") scored separately, and rules that people use at ordinary rates marked and left
out of the score. The 0 to 100 index is the combination. The rule pack in data/rules.en.json is theirs, trimmed to English.

What this is NOT: a detector that says who wrote a text. A low index tells you nothing, because most machine text scores low
(SignsOfAI measured about three in four missed on a public benchmark). A high index means the text carries many of the habits
that chat models share, and careful human writers sometimes carry them too. The line at 30 is where at most 5% of 296
human-written texts scored, measured by the SignsOfAI authors with THEIR engine. This Python port reproduces the method, not
their measurement: run `yo-detect eval` on texts you know are human before you trust any line.
"""
from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .artifacts import ArtifactReport, clean, scan
from .calibration import Calibration
from .text import script_shares

SEVERITY_ORDER = {"High": 3, "Medium": 2, "Low": 1, "Info": 0}
MIN_WORDS_FOR_READING = 649          # the shortest text the published false-positive rate was measured on
_WORD = re.compile(r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036F'\u2019\-])*", re.UNICODE)
_SENTENCE_END = re.compile(r"[.!?\u2026]+[)\"'\u201D\u2019\]]*(\s+|$)")
_PARA_SPLIT = re.compile(r"(\r?\n){2,}")
_OVERRIDES = {  # .NET-only syntax rewritten for Python; behaviour is kept (see rule-of-three handling below)
    "rhet.rule-of-three": r"\b(\w+), (\w+),? and (\w+)[.,;]",
    "fmt.emoji-heading": r"(?m)^\s{0,3}#{1,6}\s+[^\n]*[\u2190-\u21FF\u2300-\u27BF\u2600-\u26FF\u2B00-\u2BFF\U0001F000-\U0001FAFF]",
}


@dataclass(frozen=True)
class Finding:
    rule_id: str
    category: str                 # Lexical | Rhetorical | Syntactic | Statistical
    severity: str
    start: int
    end: int
    text: str
    message: str
    suggestion: str
    evidence: str
    weight: float
    at_human_rate: bool = False   # shown, but not counted: people use this at this rate


@dataclass
class RuleSummary:
    rule_id: str
    category: str
    severity: str
    count: int
    weight: float
    scored: bool
    message: str
    suggestion: str
    evidence: str
    examples: List[str]


@dataclass
class SignalsResult:
    engine: str = "signals"
    status: str = "ok"                          # ok | insufficient_text | unsupported_script
    score: Optional[float] = None               # 0 to 100
    pattern_score: float = 0.0
    rhythm_score: float = 0.0
    band: Optional[str] = None                  # below_line | above_line | well_above_line | None when no reading is given
    reading_given: bool = False                 # True only for texts long enough to have been measured
    reliability: str = "low"
    words: int = 0
    sentences: int = 0
    paragraphs: int = 0
    mean_sentence_length: float = 0.0
    burstiness: float = 0.0
    lexical_diversity: float = 0.0
    sentence_lengths: List[int] = field(default_factory=list)
    findings: List[Finding] = field(default_factory=list)
    rules: List[RuleSummary] = field(default_factory=list)
    artifacts: ArtifactReport = field(default_factory=ArtifactReport)
    cautions: List[str] = field(default_factory=list)
    calibration: str = "default"

    def strongest(self, limit: int = 5) -> List[RuleSummary]:
        scored = [r for r in self.rules if r.scored]
        return sorted(scored, key=lambda r: (-r.weight * r.count, -SEVERITY_ORDER.get(r.severity, 0)))[:limit]

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["artifacts"] = self.artifacts.to_dict()
        return d


@lru_cache(maxsize=1)
def _pack() -> Dict:
    return json.loads(Path(__file__).with_name("data").joinpath("rules.en.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _compiled() -> Tuple[Dict[str, Dict], List[Tuple[Dict, "re.Pattern[str]"]]]:
    pack = _pack()
    lookup: Dict[str, Dict] = {}
    for rule in pack["lexical"]:
        for term in rule["terms"]:
            lookup[term.lower()] = rule
    pats = []
    for rule in pack["patterns"]:
        rx = _OVERRIDES.get(rule["id"], rule["regex"])
        pats.append((rule, re.compile(rx, re.IGNORECASE)))
    return lookup, pats


def _map(density: float) -> float:
    """Weighted findings per 100 words -> 0..100 (SignsOfAI's curve: about 24 at 5, 50 at 15, 75 at 40, 90 at 100)."""
    if density <= 0:
        return 0.0
    return 100.0 / (1.0 + math.exp(-1.15 * (math.log(1 + density) - 2.8)))


def _em_dashes(text: str) -> int:
    count, fenced = 0, False
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("```") or s.startswith("~~~"):
            fenced = not fenced
            continue
        if fenced:
            continue
        line = re.sub(r"`[^`]*`", "", line)
        count += len(re.findall(r"[\u2014\u2015]", line))
        count += len(re.findall(r"(?<!-)--(?!-)", line))
    return count


def split_sentences(text: str) -> List[Tuple[int, int, int]]:
    """(start, end, words) for each sentence. Same simple rule as SignsOfAI, so rhythm is measured the same way."""
    spans: List[Tuple[int, int, int]] = []
    start = 0

    def add(a: int, b: int) -> None:
        while a < b and text[a].isspace():
            a += 1
        if a >= b:
            return
        n = len(_WORD.findall(text[a:b]))
        if n:
            spans.append((a, b, n))

    for m in _SENTENCE_END.finditer(text):
        add(start, m.end())
        start = m.end()
    if start < len(text):
        add(start, len(text))
    return spans


def analyze_signals(text: str, min_words: int = 80, calibration: Optional[Calibration] = None) -> SignalsResult:
    cal = calibration or Calibration()
    raw = text or ""
    res = SignalsResult(calibration=cal.source)
    res.artifacts = scan(raw)
    text = clean(raw)                       # every rule reads the real words, so a hidden character cannot switch one off

    words = _WORD.findall(text)
    res.words = len(words)
    shares = script_shares(text)
    if words and shares["latin"] < 0.7:
        res.status = "unsupported_script"
        res.cautions.append("Most of this text is not in the Latin alphabet (for example Nepali, Hindi or Chinese). The rules were written for English, so no estimate is given.")
        return res
    if len(words) < min_words:
        res.status = "insufficient_text"
        res.cautions.append(f"The text has {len(words)} words. At least {min_words} are needed to show anything, and {MIN_WORDS_FOR_READING}+ for a reading.")
        return res

    # ---- statistics
    sents = split_sentences(text)
    lengths = [n for _, _, n in sents]
    mean = statistics.mean(lengths) if lengths else 0.0
    sd = math.sqrt(sum((x - mean) ** 2 for x in lengths) / len(lengths)) if len(lengths) > 1 else 0.0
    burst = sd / mean if mean else 0.0
    res.sentences, res.sentence_lengths = len(sents), lengths
    res.paragraphs = len([b for b in _PARA_SPLIT.split(text) if b and b.strip() and not b.isspace() and b not in ("\n", "\r\n")])
    res.mean_sentence_length, res.burstiness = round(mean, 2), round(burst, 3)
    res.lexical_diversity = round(len({w.lower() for w in words}) / len(words), 3)

    # ---- findings
    lookup, patterns = _compiled()
    found: List[Finding] = []
    for m in _WORD.finditer(text):
        rule = lookup.get(m.group(0).lower())
        if rule:
            found.append(Finding(rule["id"], "Lexical", rule["severity"], m.start(), m.end(), m.group(0),
                                 f"“{m.group(0)}” is heavily overused in AI writing.", f"Consider: {rule['suggestion']}",
                                 rule.get("evidence", ""), rule["weight"]))
    for rule, rx in patterns:
        for m in rx.finditer(text):
            if not m.group(0):
                continue
            if rule["id"] == "rhet.rule-of-three" and all(g.isupper() or g.isdigit() for g in m.groups()):
                continue                    # lists of acronyms or numbers ("CPU, GPU, and TPU.") are ordinary
            found.append(Finding(rule["id"], rule["category"], rule["severity"], m.start(), m.end(), m.group(0), rule["message"],
                                 rule["suggestion"], rule.get("evidence", ""), rule["weight"]))
    dashes = _em_dashes(text)
    per100 = dashes / len(words) * 100
    if len(words) >= 40 and dashes >= 3 and per100 >= 1.0:
        found.append(Finding("rhet.em-dash", "Rhetorical", "High" if per100 >= 3 else "Medium" if per100 >= 1.6 else "Low", 0, 0, "",
                             f"Heavy use of dashes: {dashes} in {len(words)} words ({per100:.1f} per 100).",
                             "Keep a few; turn the rest into commas, full stops or parentheses.",
                             "A dash now and then is ordinary. The tell is density.", round(min(9.0, 2.0 + per100 * 2.0), 1)))
    found.sort(key=lambda f: (f.start, f.end))

    # ---- rules people use at ordinary rates are shown but not counted
    rates = {r["id"]: r["humanRatePer1000"] for r in _pack()["lexical"] + _pack()["patterns"] if "humanRatePer1000" in r}
    hits: Dict[str, int] = {}
    for f in found:
        hits[f.rule_id] = hits.get(f.rule_id, 0) + 1
    gated = {rid for rid, n in hits.items() if rid in rates and n / len(words) * 1000.0 <= rates[rid]}
    found = [Finding(**{**f.__dict__, "at_human_rate": True}) if f.rule_id in gated else f for f in found]
    res.findings = found

    # ---- score
    floor_words = max(len(words), 50)
    counted = [f for f in found if not f.at_human_rate]
    res.pattern_score = round(_map(sum(f.weight for f in counted) / floor_words * 100.0), 1)
    if len(sents) >= 4 and burst < 0.45:
        res.rhythm_score = round(((0.45 - burst) / 0.45) * min(1.0, len(sents) / 8.0) * 75.0, 1)
    res.score = round(100.0 * (1.0 - (1.0 - res.pattern_score / 100.0) * (1.0 - res.rhythm_score / 100.0)), 1)

    by_rule: Dict[str, List[Finding]] = {}
    for f in found:
        by_rule.setdefault(f.rule_id, []).append(f)
    for rid, fs in by_rule.items():
        f0 = fs[0]
        res.rules.append(RuleSummary(rid, f0.category, f0.severity, len(fs), f0.weight, not f0.at_human_rate, f0.message if len(fs) == 1 or not f0.text else f0.message,
                                     f0.suggestion, f0.evidence, list(dict.fromkeys(x.text.lower() if f0.category == 'Lexical' else x.text for x in fs if x.text))[:3]))
    res.rules.sort(key=lambda r: (-int(r.scored), -r.weight * r.count))

    # ---- what the score may say
    res.reading_given = len(words) >= MIN_WORDS_FOR_READING
    res.reliability = "limited" if res.reading_given else "low"
    if res.reading_given:
        res.band = "well_above_line" if res.score >= cal.elevated_from else "above_line" if res.score >= cal.uncertain_from else "below_line"
    else:
        res.cautions.append(f"Short text ({len(words)} words). The method was measured on texts of {MIN_WORDS_FOR_READING} words and more, so only the tells are shown and no reading is given. Short texts score higher by chance.")
    plain = statistics.mean(len(w) for w in words)
    if plain < 4.5 and mean < 17:
        res.cautions.append("The writing is plain, with short sentences. Detectors often wrongly flag this style, especially in work by people writing in a second language.")
    if cal.source == "default":
        res.cautions.append("The line at 30 comes from the SignsOfAI authors' measurement on 296 human texts (research articles, encyclopedia entries, learner essays). It is not measured for other kinds of writing such as news, school essays or stories.")
    return res

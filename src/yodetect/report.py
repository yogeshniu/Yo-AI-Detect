"""Putting the engines together. The results are shown side by side and never averaged into one number,
because they measure different things and can disagree."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .bert import BertEngine, BertResult
from .calibration import Calibration
from .signals import SignalsResult, analyze_signals

ENGINES = ("signals", "bert", "both")

BAND_TEXT = {
    "below_line": "below the line (no clear signals)",
    "above_line": "above the line: worth a closer look",
    "well_above_line": "well above the line: many machine-like habits",
}
LEAN_TEXT = {"leans_human": "leans human-style", "uncertain": "uncertain", "leans_ai": "leans AI-style"}

GENERAL_CAVEATS = [
    "This is a style analysis. It cannot show who wrote a text or how it was produced, and it must never be the only evidence in a decision about a person.",
    "A low result tells you very little: most machine-written text goes unnoticed. A high result only says the text shares habits with chat models, which careful human writers sometimes have too.",
    "Plain or formal writing and second-language writing are often wrongly flagged by detectors. Edited or paraphrased AI text is often missed.",
    "If something depends on the result, compare with the person's earlier writing, ask about their drafts and sources, and keep a human reviewer in charge.",
]


@dataclass
class Analysis:
    signals: Optional[SignalsResult] = None
    bert: Optional[BertResult] = None
    agreement: Optional[str] = None
    caveats: List[str] = field(default_factory=lambda: list(GENERAL_CAVEATS))

    def to_dict(self) -> Dict:
        return {
            "signals": self.signals.to_dict() if self.signals else None,
            "bert": self.bert.to_dict() if self.bert else None,
            "agreement": self.agreement,
            "caveats": self.caveats,
        }


def _agreement(s: Optional[SignalsResult], b: Optional[BertResult]) -> Optional[str]:
    if not (s and b) or s.status != "ok" or b.status != "ok":
        return None
    if not s.reading_given:
        return "The signals engine gives no reading for a text this short, so there is nothing to compare."
    s_ai = s.band in ("above_line", "well_above_line")
    s_hu = s.band == "below_line"
    b_ai, b_hu = b.leaning == "leans_ai", b.leaning == "leans_human"
    if (s_ai and b_ai) or (s_hu and b_hu):
        return "The two engines point the same way. That is still not proof: they share blind spots."
    if (s_ai and b_hu) or (s_hu and b_ai):
        return "The two engines disagree. Treat the text as undecided, and do not pick the answer you prefer."
    return "At least one engine is undecided, so there is no clear reading."


def analyze(text: str, engine: str = "signals", calibration: Optional[Calibration] = None,
            bert: Optional[BertEngine] = None, min_words: int = 80) -> Analysis:
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    out = Analysis()
    if engine in ("signals", "both"):
        out.signals = analyze_signals(text, min_words=min_words, calibration=calibration)
    if engine in ("bert", "both"):
        out.bert = (bert or BertEngine()).analyze(text, min_words=min(min_words, 40))
    out.agreement = _agreement(out.signals, out.bert)
    return out


# ----------------------------------------------------------------------------------- rendering
def to_json(a: Analysis) -> str:
    return json.dumps(a.to_dict(), ensure_ascii=False, indent=2)


def _signals_lines(s: SignalsResult, md: bool, show_all: bool) -> List[str]:
    h = (lambda t: f"### {t}") if md else (lambda t: t)
    out = [h("Signals engine (a catalogue of AI-writing tells)")]
    if s.status == "insufficient_text":
        out.append("No estimate: the text is too short.")
    elif s.status == "unsupported_script":
        out.append("No estimate: the text is not mainly in the Latin alphabet.")
    else:
        if s.reading_given:
            src = "SignsOfAI default" if s.calibration == "default" else s.calibration
            out.append(f"Index: {s.score:.0f}/100, {BAND_TEXT[s.band]}. Rules score {s.pattern_score:.0f}, sentence rhythm scores {s.rhythm_score:.0f}. (Line from: {src}.)")
        else:
            out.append(f"Index: {s.score:.0f}/100, but with {s.words} words no reading is given: only the tells below.")
        out.append(f"{s.words} words, {s.sentences} sentences, average {s.mean_sentence_length} words per sentence, rhythm variation {s.burstiness}.")
        top = s.rules if show_all else [r for r in s.rules if r.scored][:6]
        if top:
            out.append("Tells found:" if not md else "**Tells found**")
            for r in top:
                tag = "" if r.scored else " (not counted: people use this at ordinary rates)"
                ex = f" e.g. {', '.join('“' + e + '”' for e in r.examples)}" if r.examples else ""
                out.append(f"- {r.message} ×{r.count} [{r.severity}]{tag}.{ex} Fix: {r.suggestion}")
        else:
            out.append("No tells found.")
    if s.artifacts.total:
        out.append("Characters found (a fact about the file, not scored):" if not md else "**Characters found (a fact about the file, not scored)**")
        for a in s.artifacts.items:
            out.append(f"- {a.kind.replace('_', ' ')}: {a.count}; first at {a.examples[0]}")
    for c in s.cautions:
        out.append(f"Note: {c}")
    return out


def _bert_lines(b: BertResult, md: bool) -> List[str]:
    h = (lambda t: f"### {t}") if md else (lambda t: t)
    out = [h(f"BERT engine ({b.model})")]
    if b.status == "insufficient_text":
        out.append("No estimate: the text is too short.")
    elif b.status == "unsupported_script":
        out.append("No estimate: the text is not mainly in the Latin alphabet.")
    else:
        out.append(f"AI-style probability: {b.ai_probability:.0%}, {LEAN_TEXT[b.leaning]}. "
                   f"{b.share_ai_words:.0%} of the words sit in pieces scored 50% or higher.")
        if len(b.chunks) > 1:
            out.append("Piece by piece:" if not md else "**Piece by piece**")
            for c in b.chunks:
                out.append(f"- piece {c.index} ({c.words} words): {c.ai_probability:.0%}  “{c.preview}”")
    for c in b.cautions:
        out.append(f"Note: {c}")
    return out


def to_text(a: Analysis, show_all: bool = False, markdown: bool = False) -> str:
    lines: List[str] = ["# Yo AI Detect report", ""] if markdown else ["Yo AI Detect report", "=" * 19, ""]
    if a.signals:
        lines += _signals_lines(a.signals, markdown, show_all) + [""]
    if a.bert:
        lines += _bert_lines(a.bert, markdown) + [""]
    if a.agreement:
        lines += [("**Together:** " if markdown else "Together: ") + a.agreement, ""]
    lines.append("## How to read this" if markdown else "How to read this")
    lines += [f"- {c}" for c in a.caveats]
    return "\n".join(lines) + "\n"

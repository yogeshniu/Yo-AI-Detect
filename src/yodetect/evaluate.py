"""Measure the engines on YOUR labelled samples, with the number that matters most first: how often HUMAN writing is flagged.

Put texts you know are human in one folder and texts you know are machine-written in another (one text per .txt or .md file).
The key figure is the false-positive rate on the human folder, because that is the harm a detector does to a person. Detection
rate on the machine folder only means something for the generators and the kind of writing you put in it.

Method for the line follows SignsOfAI's: choose the lowest score at which no more than `target_fpr` of the human texts are flagged,
and report the Wilson interval, because a small folder gives a very wide range.
"""
from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .calibration import Calibration


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - m) / d), min(1.0, (c + m) / d))


def auc(human: List[float], machine: List[float]) -> Optional[float]:
    """Probability that a random machine text scores higher than a random human text (0.5 = no better than chance)."""
    if not human or not machine:
        return None
    wins = sum((m > h) + 0.5 * (m == h) for m in machine for h in human)
    return wins / (len(human) * len(machine))


def read_folder(path: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for root, _dirs, files in os.walk(path):
        for name in sorted(files):
            if name.lower().endswith((".txt", ".md", ".markdown")):
                with open(os.path.join(root, name), "r", encoding="utf-8", errors="replace") as f:
                    out.append((os.path.relpath(os.path.join(root, name), path), f.read()))
    return out


@dataclass
class EngineEval:
    engine: str
    scale: str                          # what the scores mean
    human_n: int = 0
    machine_n: int = 0
    skipped: int = 0                    # texts the engine declined to score (too short, wrong script)
    auc: Optional[float] = None
    human_flagged: Optional[int] = None
    human_fpr: Optional[float] = None
    human_fpr_interval: Optional[Tuple[float, float]] = None
    machine_detected: Optional[int] = None
    machine_tpr: Optional[float] = None
    line_used: Optional[float] = None
    suggested_line: Optional[float] = None
    suggested_line_note: str = ""
    human_scores: List[float] = field(default_factory=list)
    machine_scores: List[float] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)      # extra findings, such as piece-level false alarms
    groups: Dict[str, Dict] = field(default_factory=dict)   # per sub-folder (for example per book): texts, flagged, highest score

    def to_dict(self) -> Dict:
        return asdict(self)


def evaluate(engine: str, scorer: Callable[[str], Optional[float]], human: List[str], machine: List[str],
             line: float, scale: str, target_fpr: float = 0.05, step: float = 1.0) -> EngineEval:
    ev = EngineEval(engine=engine, scale=scale, line_used=line)
    hs = [s for s in (scorer(t) for t in human) if s is not None]
    ms = [s for s in (scorer(t) for t in machine) if s is not None]
    ev.skipped = (len(human) - len(hs)) + (len(machine) - len(ms))
    ev.human_n, ev.machine_n, ev.human_scores, ev.machine_scores = len(hs), len(ms), hs, ms
    if not hs:
        ev.warnings.append("No human text could be scored, so no false-positive rate can be given.")
        return ev
    ev.auc = auc(hs, ms)
    k = sum(1 for s in hs if s >= line)
    ev.human_flagged, ev.human_fpr, ev.human_fpr_interval = k, k / len(hs), wilson(k, len(hs))
    if ms:
        d = sum(1 for s in ms if s >= line)
        ev.machine_detected, ev.machine_tpr = d, d / len(ms)
    # the lowest line that flags at most target_fpr of the human texts
    top = max(hs + ms + [line]) + step
    cand = 0.0
    chosen = None
    while cand <= top:
        if sum(1 for s in hs if s >= cand) / len(hs) <= target_fpr:
            chosen = cand
            break
        cand += step
    ev.suggested_line = chosen
    ev.suggested_line_note = f"lowest score where at most {target_fpr:.0%} of your {len(hs)} human texts are flagged"
    if len(hs) < 20:
        ev.warnings.append(f"Only {len(hs)} human texts: even with zero flagged, the true false-positive rate could be as high as {wilson(0, len(hs))[1]:.0%}. "
                           f"Roughly 75 or more human texts are needed to show a rate under 5%.")
    if len(ms) < 20 and ms:
        ev.warnings.append(f"Only {len(ms)} machine texts: the detection rate is a rough guess.")
    if ev.human_fpr is not None and ev.human_fpr > target_fpr:
        ev.warnings.append(f"At the line {line:g}, {ev.human_fpr:.0%} of your human texts are flagged, above the {target_fpr:.0%} you would want.")
    return ev


def group_summary(names: List[str], texts: List[str], scorer: Callable[[str], Optional[float]], line: float) -> Dict[str, Dict]:
    """Per first-level sub-folder: how many texts were scored and flagged, and the highest score."""
    out: Dict[str, Dict] = {}
    for rel, text in zip(names, texts):
        g = rel.replace("\\", "/").split("/")[0] if ("/" in rel.replace("\\", "/")) else "(top folder)"
        s = scorer(text)
        if s is None:
            continue
        d = out.setdefault(g, {"n": 0, "flagged": 0, "highest": 0.0})
        d["n"] += 1
        d["flagged"] += 1 if s >= line else 0
        d["highest"] = max(d["highest"], s)
    return out


def render(evals: List[EngineEval], markdown: bool = False) -> str:
    out: List[str] = ["# Evaluation" if markdown else "Evaluation", ""]
    for e in evals:
        out.append(f"## {e.engine}" if markdown else e.engine.upper())
        out.append(f"Scale: {e.scale}. Line used: {e.line_used:g}.")
        out.append(f"Texts scored: {e.human_n} human, {e.machine_n} machine ({e.skipped} declined).")
        if e.human_fpr is not None:
            lo, hi = e.human_fpr_interval
            out.append(f"HUMAN texts flagged: {e.human_flagged} of {e.human_n} = {e.human_fpr:.1%} (95% range {lo:.1%} to {hi:.1%})   <- the number that matters")
        if e.machine_tpr is not None:
            out.append(f"Machine texts flagged: {e.machine_detected} of {e.machine_n} = {e.machine_tpr:.1%}")
        if e.auc is not None:
            out.append(f"Separation (AUC): {e.auc:.2f}  (0.50 = no better than chance, 1.00 = perfect)")
        if e.suggested_line is not None:
            out.append(f"Suggested line for your data: {e.suggested_line:g} ({e.suggested_line_note})")
        for n in e.notes:
            out.append(f"NOTE: {n}")
        if e.groups:
            out.append("By folder (texts scored, flagged, highest score):")
            for g, d in sorted(e.groups.items(), key=lambda kv: (-kv[1]["flagged"], -kv[1]["highest"])):
                out.append(f"  {g[:50]:50} {d['n']:3} {d['flagged']:3} {d['highest']:6.1f}")
        for w in e.warnings:
            out.append(f"WARNING: {w}")
        out.append("")
    return "\n".join(out)

"""Where the line sits. The defaults come from the SignsOfAI authors' measurement of THEIR engine: at 30 out of 100, at most 5% of
296 human-written texts were flagged. This port has not been re-measured, so treat the line as a starting point.
`yo-detect eval --save-calibration` writes lines measured on your own labelled samples, and `--calibration file.json` uses them."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class Calibration:
    uncertain_from: float = 30.0      # the line: where a text is "above the line"
    elevated_from: float = 50.0       # clearly above it
    source: str = "default"

    def band(self, score: float) -> str:
        if score >= self.elevated_from:
            return "well_above_line"
        if score >= self.uncertain_from:
            return "above_line"
        return "below_line"

    def to_dict(self) -> Dict:
        return {"uncertain_from": self.uncertain_from, "elevated_from": self.elevated_from, "source": self.source}

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Calibration":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        lo, hi = float(d["uncertain_from"]), float(d["elevated_from"])
        if not (0 <= lo <= hi <= 100):
            raise ValueError("A calibration file needs 0 <= uncertain_from <= elevated_from <= 100.")
        return cls(lo, hi, str(d.get("source", path)))

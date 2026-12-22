"""Write the website tool's rule file from this repository's rule pack, so the Python package stays the single source.

    python tools/export_web.py path/to/site/assets/js/tools/aisigrules.js

The website tool (assets/js/tools/aisignals.js on https://yogeshsn.com.np) is a JavaScript port of src/yodetect/signals.py. After changing a rule
or a weight here, run this and compare the two on the example texts.
"""
import json
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "yodetect" / "data" / "rules.en.json"
OVERRIDE = {"rhet.rule-of-three": r"\b(\w+), (\w+),? and (\w+)[.,;]"}      # the all-capitals exception is applied in code


def main(out_path: str) -> None:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    out = {"lexical": [], "patterns": []}
    for r in d["lexical"]:
        o = {"id": r["id"], "w": r["weight"], "sev": r["severity"], "terms": r["terms"], "fix": r["suggestion"]}
        if r.get("evidence"):
            o["ev"] = r["evidence"]
        if "humanRatePer1000" in r:
            o["rate"] = r["humanRatePer1000"]
        out["lexical"].append(o)
    for r in d["patterns"]:
        rx, flags = OVERRIDE.get(r["id"], r["regex"]), "gi"
        if rx.startswith("(?m)"):
            rx, flags = rx[4:], "gim"
        assert "(?-i" not in rx and "\\p{" not in rx and not re.search(r"\(\?[a-z]", rx), r["id"]
        o = {"id": r["id"], "cat": r["category"], "w": r["weight"], "sev": r["severity"], "rx": rx, "fl": flags, "msg": r["message"], "fix": r["suggestion"]}
        if r.get("evidence"):
            o["ev"] = r["evidence"]
        if "humanRatePer1000" in r:
            o["rate"] = r["humanRatePer1000"]
        out["patterns"].append(o)
    js = ("/* Rule pack for the AI Writing Signals tool. Adapted from SignsOfAI (c) 2026 Pedro Hernandez, PeopleWorks, MIT licence:\n"
          " * https://github.com/peopleworks/SignsofAI  (trimmed to the English rules; regular expressions converted for JavaScript). */\n"
          "window.AISIG_RULES = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n")
    Path(out_path).write_text(js, encoding="utf-8", newline="\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])

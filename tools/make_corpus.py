"""Make a folder of known-human text samples from PDF books you already have, for `yo-detect eval`.

    pip install pymupdf
    python tools/make_corpus.py --src "D:/Books" --out corpus_local --per-book 12

What it does, and why:
  * Finds PDFs and drops duplicates (the same book saved in two folders counts once).
  * Skips scanned books (no text layer) and says so. They need OCR first.
  * Keeps only books whose copyright year is before 2022 (read from the first pages), because only text written before 2022 can be
    called human with confidence. Books with no year are skipped unless you pass --unknown include.
  * Keeps only English prose paragraphs: no tables, equations, captions, reference lists or text in other languages.
  * Cuts samples of about 650 to 900 words, spread evenly through each book, one sub-folder per book.
  * Writes manifest.json (book, pages, words, year) so every sample can be traced. The samples themselves are text from copyrighted
    books: keep them on your computer. Do not commit them, share them or upload them. (`corpus_local/` is in .gitignore.)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

STOPWORDS = set("the of and to in a is that for it as with was on be by this are or from at which an have not but can has their these".split())


def english_ratio(text: str) -> float:
    words = re.findall(r"[a-z]+", text.lower())
    return sum(1 for w in words if w in STOPWORDS) / max(1, len(words))


def good_line(line: str) -> bool:
    w = re.findall(r"[A-Za-z][A-Za-z'\u2019\-]*", line)
    if len(w) < 7:
        return False
    c = re.sub(r"\s", "", line)
    if sum(x.isalpha() for x in c) / max(1, len(c)) < 0.86 or sum(x.isdigit() for x in c) / max(1, len(c)) > 0.05:
        return False
    if re.match(r"\s*(Figure|Fig\.|Table|Eq\.|Equation|Source|Note)\b", line) or "....." in line or "http" in line or "www." in line:
        return False
    return True


def good_paragraph(p: str) -> bool:
    words = p.split()
    if len(words) < 45 or len(re.findall(r"[.!?](?:\s|$)", p)) < 2:
        return False
    if len(re.findall(r"\bet al\b|\(\d{4}[a-z]?\)", p)) > 3:          # reference-heavy passages
        return False
    if p.upper() == p:
        return False
    avg = sum(len(re.sub(r"[^A-Za-z]", "", w)) for w in words) / len(words)
    return 3.6 <= avg <= 7.0 and english_ratio(p) >= 0.22


def year_hint(first_pages_text: str) -> Optional[int]:
    """The latest plausible publication year found next to a copyright or publication word in the first pages."""
    years = []
    for m in re.finditer(r"(?:\u00a9|copyright|published|edition|reprinted|first printed|printed in)\D{0,40}?((?:19|20)\d{2})", first_pages_text, re.I):
        y = int(m.group(1))
        if 1900 <= y <= 2035:
            years.append(y)
    return max(years) if years else None


def build_samples(paragraphs: List[Tuple[int, str]], words_target: int = 650) -> List[Tuple[Tuple[int, int], str]]:
    out, cur, cw = [], [], 0
    for page, p in paragraphs:
        cur.append((page, p))
        cw += len(p.split())
        if cw >= words_target:
            out.append(((cur[0][0], cur[-1][0]), "\n\n".join(x[1] for x in cur)))
            cur, cw = [], 0
    return out


def pick_evenly(items: list, n: int) -> list:
    if len(items) <= n:
        return items
    return [items[int(i * len(items) / n)] for i in range(n)]


def file_key(path: Path) -> str:
    h = hashlib.sha1()
    h.update(str(path.stat().st_size).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
    return h.hexdigest()


def extract(path: Path):
    import warnings
    warnings.filterwarnings("ignore")
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    d = fitz.open(str(path))
    n = len(d)
    probe = [len(d[int(i * n / 15)].get_text()) for i in range(min(15, n))] if n else [0]
    if sorted(probe)[len(probe) // 2] < 200:
        return {"status": "scanned", "pages": n}
    front = " ".join(d[i].get_text() for i in range(min(6, n)))
    year = year_hint(front)
    paras: List[Tuple[int, str]] = []
    for i in range(min(max(2, n // 10), 40), max(n - max(1, n // 12), 1)):
        cur: List[str] = []
        for line in d[i].get_text().split("\n"):
            line = line.strip()
            if good_line(line):
                cur.append(line)
            elif cur:
                paras.append((i + 1, " ".join(cur)))
                cur = []
        if cur:
            paras.append((i + 1, " ".join(cur)))
    paras = [(pg, re.sub(r"-\s+(?=[a-z])", "", p)) for pg, p in paras]
    paras = [(pg, p) for pg, p in paras if good_paragraph(p)]
    return {"status": "ok", "pages": n, "year": year, "paragraphs": paras}


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:50] or "book"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, nargs="+", help="one or more folders with PDF books (searched recursively; the same book in two folders counts once)")
    ap.add_argument("--out", default="corpus_local")
    ap.add_argument("--per-book", type=int, default=12)
    ap.add_argument("--words", type=int, default=650, help="minimum words per sample")
    ap.add_argument("--before", type=int, default=2022, help="only books with a copyright year earlier than this")
    ap.add_argument("--unknown", choices=("include", "exclude"), default="exclude", help="books with no readable year")
    ap.add_argument("--exclude", default=r"(GRE|TOEFL|Barron|Manhattan|Solution Manual|Subramanya.*Solution)", help="regular expression for paths to skip (test-prep books and solution manuals are not natural writing)")
    ap.add_argument("--max-books", type=int, default=0)
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seen: Dict[str, Path] = {}
    pdfs: List[Path] = []
    dup = skipped_pattern = 0
    walkers = [x for root in a.src for x in os.walk(root)]
    for dp, _dn, fn in walkers:
        for f in sorted(fn):
            if f.lower().endswith(".pdf"):
                p = Path(dp) / f
                if re.search(a.exclude, str(p), re.I):
                    skipped_pattern += 1
                    continue
                try:
                    k = file_key(p)
                except OSError:
                    continue
                if k in seen:
                    dup += 1
                    continue
                seen[k] = p
                pdfs.append(p)
    pdfs.sort(key=lambda p: p.name.lower())
    if a.max_books:
        pdfs = pdfs[:a.max_books]
    manifest: List[Dict] = []
    stats = {"books": len(pdfs), "duplicates": dup, "excluded_by_pattern": skipped_pattern, "scanned": 0, "too_new": 0, "unknown_year": 0, "no_prose": 0, "used": 0, "samples": 0, "errors": 0}
    for p in pdfs:
        try:
            r = extract(p)
        except Exception as exc:                                     # damaged or protected files
            stats["errors"] += 1
            print(f"  error   {p.name[:70]}: {exc}", file=sys.stderr)
            continue
        if r["status"] == "scanned":
            stats["scanned"] += 1
            print(f"  scanned {p.name[:80]}  (no text layer; needs OCR)")
            continue
        y = r["year"]
        if y is not None and y >= a.before:
            stats["too_new"] += 1
            print(f"  too new {p.name[:80]}  (year {y})")
            continue
        if y is None and a.unknown == "exclude":
            stats["unknown_year"] += 1
            print(f"  no year {p.name[:80]}  (skipped; use --unknown include to keep)")
            continue
        samples = pick_evenly(build_samples(r["paragraphs"], a.words), a.per_book)
        if not samples:
            stats["no_prose"] += 1
            print(f"  no prose {p.name[:80]}")
            continue
        folder = out / slug(p.stem)
        folder.mkdir(parents=True, exist_ok=True)
        for i, ((p0, p1), text) in enumerate(samples, 1):
            (folder / f"{i:02d}.txt").write_text(text, encoding="utf-8")
            manifest.append({"book": p.name, "folder": folder.name, "sample": i, "pages": [p0, p1], "words": len(text.split()), "year": y})
        stats["used"] += 1
        stats["samples"] += len(samples)
        print(f"  ok      {p.name[:80]}  year {y if y else '?'}  {len(samples)} samples")
    (out / "manifest.json").write_text(json.dumps({"stats": stats, "samples": manifest}, indent=1), encoding="utf-8")
    print("\n" + json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

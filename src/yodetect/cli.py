from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__
from .artifacts import clean, scan
from .bert import MODEL_ID, BertEngine, EngineUnavailable
from .calibration import Calibration
from .evaluate import evaluate, group_summary, read_folder, render
from .models import MODEL_ENGINES
from .report import ENGINES, analyze, to_json, to_text
from .signals import analyze_signals


def _read(path: Optional[str]) -> str:
    if path:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    return sys.stdin.read()


def _calibration(path: Optional[str]) -> Optional[Calibration]:
    return Calibration.load(path) if path else None


def _cmd_analyze(a: argparse.Namespace) -> int:
    text = _read(a.path)
    bert = BertEngine(model_name=a.model, device=a.device) if a.engine in ("bert", "both", "all") else None
    models = {n: MODEL_ENGINES[n](device=a.device) for n in ("desklib", "e5") if a.engine in (n, "all")}
    try:
        result = analyze(text, engine=a.engine, calibration=_calibration(a.calibration), bert=bert, min_words=a.min_words, models=models)
    except EngineUnavailable as exc:
        print(f"yo-detect: {exc}", file=sys.stderr)
        return 2
    if a.format == "json":
        print(to_json(result))
    else:
        print(to_text(result, show_all=a.all_rules, markdown=(a.format == "markdown")), end="")
    return 0


def _cmd_clean(a: argparse.Namespace) -> int:
    text = _read(a.path)
    report = scan(text)
    cleaned = clean(text)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(cleaned)
    else:
        sys.stdout.write(cleaned)
    if report.total:
        kinds = ", ".join(f"{i.kind.replace('_', ' ')} ×{i.count}" for i in report.items)
        print(f"yo-detect: cleaned {report.total} characters ({kinds}).", file=sys.stderr)
    else:
        print("yo-detect: nothing to clean.", file=sys.stderr)
    return 0


def _cmd_eval(a: argparse.Namespace) -> int:
    pairs = read_folder(a.human)
    human_names = [n for n, _ in pairs]
    human = [t for _, t in pairs]
    machine = [t for _, t in read_folder(a.ai)] if a.ai else []
    if not human:
        print(f"yo-detect: no .txt or .md files found in {a.human}", file=sys.stderr)
        return 1
    cal = _calibration(a.calibration) or Calibration()
    evals = []
    if a.engine in ("signals", "both", "all"):
        line = a.line if a.line is not None else cal.uncertain_from
        scorer = lambda t: (lambda r: r.score if r.status == "ok" else None)(analyze_signals(t, min_words=a.min_words, calibration=cal))
        se = evaluate("signals", scorer, human, machine, line, "0 to 100 index", a.target_fpr)
        if a.by_folder:
            se.groups = group_summary(human_names, human, scorer, line)
        evals.append(se)
    for name in ("bert", "desklib", "e5"):
        if not (a.engine in (name, "all") or (name == "bert" and a.engine == "both")):
            continue
        engine = MODEL_ENGINES[name](model_name=a.model if name == "bert" else None, device=a.device)
        try:
            engine._load()
        except EngineUnavailable as exc:
            print(f"yo-detect: {exc}", file=sys.stderr)
            return 2
        cache = {}

        def run_bert(t, engine=engine, cache=cache):
            if t not in cache:
                cache[t] = engine.analyze(t, min_words=min(a.min_words, 40), explain=False)
            return cache[t]

        scorer = lambda t: (lambda r: r.ai_probability * 100 if r.status == "ok" else None)(run_bert(t))
        be = evaluate(name, scorer, human, machine, a.bert_line, "AI-style probability in %", a.target_fpr)
        pieces = [c.ai_probability for t in human for c in run_bert(t).chunks]
        if pieces:
            high = sum(1 for p in pieces if p >= 0.9)
            texts_hit = sum(1 for t in human if any(c.ai_probability >= 0.9 for c in run_bert(t).chunks))
            be.notes.append(f"Pieces of your HUMAN texts scored 90% or higher: {high} of {len(pieces)} pieces, in {texts_hit} of {len(human)} texts. "
                            "Averages can hide single paragraphs that were wrongly scored as AI-style.")
        if a.by_folder:
            be.groups = group_summary(human_names, human, scorer, a.bert_line)
        evals.append(be)
    if a.save_calibration:
        sig = next((e for e in evals if e.engine == "signals"), None)
        if not sig or sig.suggested_line is None:
            print("yo-detect: --save-calibration needs the signals engine and some scored human texts.", file=sys.stderr)
            return 1
        Calibration(sig.suggested_line, max(sig.suggested_line + 20, 50.0), f"measured on {sig.human_n} human texts in {a.human}").save(a.save_calibration)
        print(f"yo-detect: wrote {a.save_calibration}", file=sys.stderr)
    if a.format == "json":
        print(json.dumps([e.to_dict() for e in evals], ensure_ascii=False, indent=2))
    else:
        print(render(evals, markdown=(a.format == "markdown")), end="")
    return 0


def _cmd_serve(a: argparse.Namespace) -> int:
    from .serve import DEFAULT_ORIGINS, serve
    origins = tuple(DEFAULT_ORIGINS) + tuple(a.allow_origin or ())
    try:
        serve(a.host, a.port, origins, model=a.model, device=a.device)
    except OSError as exc:
        print(f"yo-detect: could not start the server on port {a.port}: {exc}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="yo-detect", description="Writing-style signals and an optional trained model, with honest limits. Not proof of authorship.")
    p.add_argument("--version", action="version", version=f"yo-detect {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    an = sub.add_parser("analyze", help="Analyze a text file (or standard input).")
    an.add_argument("path", nargs="?", help="Text file. Reads standard input when omitted.")
    an.add_argument("--engine", choices=ENGINES, default="signals", help="signals (default), bert, desklib, e5, both (signals+bert) or all")
    an.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    an.add_argument("--all-rules", action="store_true", help="also list the rules that were not counted")
    an.add_argument("--calibration", help="JSON file written by 'eval --save-calibration'")
    an.add_argument("--min-words", type=int, default=80)
    an.add_argument("--model", default=MODEL_ID, help="Hugging Face model name or local folder for the BERT engine")
    an.add_argument("--device", help="cpu or cuda (BERT engine)")
    an.set_defaults(func=_cmd_analyze)

    cl = sub.add_parser("clean", help="Remove hidden characters and restore look-alike letters; prints what was found.")
    cl.add_argument("path", nargs="?")
    cl.add_argument("-o", "--output", help="write the cleaned text to this file instead of standard output")
    cl.set_defaults(func=_cmd_clean)

    ev = sub.add_parser("eval", help="Measure the engines on your own labelled folders of texts.")
    ev.add_argument("--human", required=True, help="folder of texts you KNOW are human-written")
    ev.add_argument("--ai", help="folder of machine-written texts (optional)")
    ev.add_argument("--engine", choices=ENGINES, default="signals")
    ev.add_argument("--line", type=float, help="score at or above which a text counts as flagged (signals; default from calibration)")
    ev.add_argument("--bert-line", type=float, default=70.0, help="probability in %% at or above which a text is flagged (model engines)")
    ev.add_argument("--target-fpr", type=float, default=0.05, help="share of human texts you accept flagging (default 0.05)")
    ev.add_argument("--by-folder", action="store_true", help="also show results for each sub-folder of --human (for example each book)")
    ev.add_argument("--save-calibration", help="write the suggested line for the signals engine to this JSON file")
    ev.add_argument("--calibration")
    ev.add_argument("--min-words", type=int, default=80)
    ev.add_argument("--format", choices=("text", "json", "markdown"), default="text")
    ev.add_argument("--model", default=MODEL_ID)
    ev.add_argument("--device")
    ev.set_defaults(func=_cmd_eval)

    sv = sub.add_parser("serve", help="Run a local server so a web page you trust (the website tool) can use your BERT engine.")
    sv.add_argument("--host", default="127.0.0.1", help="keep the default so only this computer can connect")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--allow-origin", action="append", help="web page address allowed to use it, e.g. https://example.org (repeatable)")
    sv.add_argument("--model", default=MODEL_ID)
    sv.add_argument("--device")
    sv.set_defaults(func=_cmd_serve)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"yo-detect: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"yo-detect: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

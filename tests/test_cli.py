import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest

from tests import common
from yodetect.cli import main

HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


def run(*args, stdin=None):
    out, err = io.StringIO(), io.StringIO()
    old = sys.stdin
    if stdin is not None:
        sys.stdin = io.StringIO(stdin)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(list(args))
            except SystemExit as exc:                      # argparse errors
                code = int(exc.code or 0)
    finally:
        sys.stdin = old
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ai = os.path.join(self.tmp.name, "ai.txt")
        with open(self.ai, "w", encoding="utf-8") as f:
            f.write(common.long_ai())

    def test_text_report(self):
        code, out, _ = run("analyze", self.ai)
        self.assertEqual(code, 0)
        self.assertIn("Index:", out)
        self.assertIn("How to read this", out)

    def test_json_report(self):
        code, out, _ = run("analyze", self.ai, "--format", "json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["signals"]["status"], "ok")
        self.assertTrue(data["signals"]["reading_given"])

    def test_markdown_and_standard_input(self):
        code, out, _ = run("analyze", "--format", "markdown", stdin=common.long_human())
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("# Yo AI Detect report"))

    def test_missing_file_is_an_error(self):
        code, _, err = run("analyze", os.path.join(self.tmp.name, "nope.txt"))
        self.assertEqual(code, 1)
        self.assertIn("yo-detect:", err)

    @unittest.skipIf(HAS_TORCH, "only meaningful without the optional libraries")
    def test_bert_without_libraries_exits_with_a_hint(self):
        code, _, err = run("analyze", self.ai, "--engine", "bert")
        self.assertEqual(code, 2)
        self.assertIn("pip install", err)

    def test_clean_command(self):
        dirty = os.path.join(self.tmp.name, "dirty.txt")
        out_path = os.path.join(self.tmp.name, "clean.txt")
        with open(dirty, "w", encoding="utf-8") as f:
            f.write("a\u200bb d\u0435lve")
        code, _, err = run("clean", dirty, "-o", out_path)
        self.assertEqual(code, 0)
        self.assertIn("cleaned 2 characters", err)
        with open(out_path, encoding="utf-8") as f:
            self.assertEqual(f.read(), "ab delve")

    def test_eval_and_saved_calibration(self):
        cal = os.path.join(self.tmp.name, "cal.json")
        code, out, err = run("eval", "--human", str(common.EXAMPLES / "human"), "--ai", str(common.EXAMPLES / "ai"), "--save-calibration", cal)
        self.assertEqual(code, 0, err)
        self.assertIn("the number that matters", out)
        with open(cal, encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("measured on 3 human texts", data["source"])
        code, out, _ = run("analyze", self.ai, "--calibration", cal)
        self.assertEqual(code, 0)
        self.assertIn("measured on 3 human texts", out)

    def test_eval_needs_human_texts(self):
        empty = os.path.join(self.tmp.name, "empty")
        os.mkdir(empty)
        code, _, err = run("eval", "--human", empty)
        self.assertEqual(code, 1)
        self.assertIn("no .txt or .md files", err)

    def test_version_and_help(self):
        code, out, _ = run("--version")
        self.assertEqual(code, 0)
        self.assertIn("yo-detect", out)


if __name__ == "__main__":
    unittest.main()

import json
import unittest

from tests import common
from yodetect.bert import BertEngine
from yodetect.report import analyze, to_json, to_text


def fake(p):
    return BertEngine(predictor=lambda texts: [p] * len(texts))


class ReportTests(unittest.TestCase):
    def test_signals_only(self):
        a = analyze(common.long_ai(), engine="signals")
        self.assertIsNotNone(a.signals)
        self.assertIsNone(a.bert)
        self.assertIsNone(a.agreement)

    def test_agreement_when_both_point_the_same_way(self):
        a = analyze(common.long_ai(), engine="both", bert=fake(0.95))
        self.assertIn("same way", a.agreement)

    def test_disagreement_is_stated_plainly(self):
        a = analyze(common.long_ai(), engine="both", bert=fake(0.05))
        self.assertIn("disagree", a.agreement)

    def test_no_comparison_for_a_short_text(self):
        a = analyze(common.read("ai", "ai_1.txt"), engine="both", bert=fake(0.9))
        self.assertIn("no reading", a.agreement)

    def test_text_report_always_carries_the_caveats(self):
        out = to_text(analyze(common.long_human(), engine="signals"))
        self.assertIn("How to read this", out)
        self.assertIn("never be the only evidence", out)
        self.assertNotIn("% AI", out)

    def test_markdown_and_json(self):
        a = analyze(common.long_ai(), engine="both", bert=fake(0.9))
        self.assertTrue(to_text(a, markdown=True).startswith("# Yo AI Detect report"))
        data = json.loads(to_json(a))
        self.assertEqual(data["signals"]["engine"], "signals")
        self.assertEqual(data["bert"]["leaning"], "leans_ai")
        self.assertIn("caveats", data)

    def test_unknown_engine_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze("text", engine="magic")


class ExtraEngineTests(unittest.TestCase):
    def test_all_runs_every_engine_and_counts_their_calls(self):
        a = analyze(common.long_ai(), engine="all", bert=fake(0.95), models={"desklib": fake(0.95), "e5": fake(0.05)})
        self.assertEqual(sorted(a.models), ["desklib", "e5"])
        self.assertIn("do not agree", a.agreement)
        self.assertIn("models", a.to_dict())

    def test_one_extra_engine_on_its_own(self):
        a = analyze(common.long_ai(), engine="e5", models={"e5": fake(0.9)})
        self.assertIsNone(a.signals)
        self.assertIsNone(a.bert)
        self.assertEqual(list(a.models), ["e5"])


if __name__ == "__main__":
    unittest.main()

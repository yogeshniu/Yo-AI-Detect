import unittest

from tests import common
from yodetect.evaluate import auc, evaluate, read_folder, render, wilson


class MetricTests(unittest.TestCase):
    def test_wilson_interval(self):
        lo, hi = wilson(0, 296)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.0128, places=3)          # about 1.3%, as in the SignsOfAI report
        lo, hi = wilson(2, 296)
        self.assertAlmostEqual(lo, 0.0019, places=3)
        self.assertAlmostEqual(hi, 0.0243, places=3)
        self.assertEqual(wilson(0, 0), (0.0, 1.0))

    def test_auc(self):
        self.assertEqual(auc([1, 2, 3], [4, 5, 6]), 1.0)
        self.assertEqual(auc([4, 5, 6], [1, 2, 3]), 0.0)
        self.assertEqual(auc([1, 1], [1, 1]), 0.5)
        self.assertIsNone(auc([], [1]))


class EvaluateTests(unittest.TestCase):
    def test_false_positive_rate_and_suggested_line(self):
        human = [str(x) for x in (5, 8, 12, 15, 20, 22, 25, 28, 31, 40)]
        machine = [str(x) for x in (45, 55, 65, 75)]
        ev = evaluate("signals", lambda t: float(t), human, machine, line=30, scale="test", target_fpr=0.10)
        self.assertEqual(ev.human_flagged, 2)
        self.assertAlmostEqual(ev.human_fpr, 0.2)
        self.assertEqual(ev.machine_detected, 4)
        self.assertEqual(ev.auc, 1.0)
        self.assertEqual(ev.suggested_line, 32.0)             # lowest line that flags at most 10% (one of ten) of the human texts: only the 40
        self.assertTrue(any("Only 10 human texts" in w for w in ev.warnings))
        self.assertTrue(any("above the 10%" in w for w in ev.warnings))

    def test_declined_texts_are_counted_not_hidden(self):
        ev = evaluate("signals", lambda t: None if t == "x" else float(t), ["1", "x", "3"], ["9"], 30, "test")
        self.assertEqual(ev.skipped, 1)
        self.assertEqual(ev.human_n, 2)

    def test_no_human_text_means_no_rate(self):
        ev = evaluate("signals", lambda t: None, ["x"], [], 30, "test")
        self.assertIsNone(ev.human_fpr)
        self.assertTrue(ev.warnings)

    def test_folder_reading_and_rendering(self):
        files = read_folder(str(common.EXAMPLES / "human"))
        self.assertEqual(len(files), 3)
        ev = evaluate("signals", lambda t: 1.0, [t for _, t in files], [], 30, "test")
        out = render([ev])
        self.assertIn("the number that matters", out)
        self.assertIn("WARNING", out)


if __name__ == "__main__":
    unittest.main()

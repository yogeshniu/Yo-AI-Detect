import re
import unittest

from tests import common
from yodetect.signals import MIN_WORDS_FOR_READING, _compiled, analyze_signals


class SignalsTests(unittest.TestCase):
    def test_every_rule_compiles(self):
        lookup, patterns = _compiled()
        self.assertGreaterEqual(len(lookup), 90)
        self.assertEqual(len(patterns), 42)

    def test_short_text_gives_no_estimate(self):
        r = analyze_signals("Too short to say anything.")
        self.assertEqual(r.status, "insufficient_text")
        self.assertIsNone(r.score)

    def test_nepali_text_is_not_scored(self):
        r = analyze_signals("नेपाल सुन्दर देश हो । " * 60)
        self.assertEqual(r.status, "unsupported_script")
        self.assertIsNone(r.score)

    def test_machine_like_examples_score_far_above_human_like_ones(self):
        for name in ("ai_1.txt", "ai_2.txt", "ai_3.txt"):
            self.assertGreaterEqual(analyze_signals(common.read("ai", name)).score, 60, name)
        for name in ("human_1.txt", "human_2.txt", "human_3.txt"):
            self.assertLessEqual(analyze_signals(common.read("human", name)).score, 20, name)

    def test_no_reading_below_the_measured_length(self):
        r = analyze_signals(common.read("ai", "ai_1.txt"))
        self.assertEqual(r.status, "ok")
        self.assertFalse(r.reading_given)
        self.assertIsNone(r.band)
        self.assertTrue(any(str(MIN_WORDS_FOR_READING) in c for c in r.cautions))
        self.assertGreater(len(r.rules), 5)           # the tells are still shown

    def test_reading_given_for_long_text(self):
        human = analyze_signals(common.long_human())
        ai = analyze_signals(common.long_ai())
        self.assertTrue(human.reading_given and ai.reading_given)
        self.assertEqual(human.band, "below_line")
        self.assertEqual(ai.band, "well_above_line")

    def test_rules_at_ordinary_rates_are_shown_but_not_counted(self):
        filler = " ".join(["The river rose slowly during the long afternoon while the villagers watched from the hill."] * 100)
        text = filler + " It was just a small flood. " + filler      # one \"just\" in about 3,000 words is an ordinary rate
        r = analyze_signals(text)
        just = [f for f in r.findings if f.rule_id == "lex.just"]
        self.assertEqual(len(just), 1)
        self.assertTrue(just[0].at_human_rate)
        rule = [x for x in r.rules if x.rule_id == "lex.just"][0]
        self.assertFalse(rule.scored)

    def test_hidden_characters_cannot_switch_a_rule_off(self):
        base = "We d" + "elve" + " into the tapestry of data. " * 1
        text = ("Plain sentence about water. " * 30) + base
        plain = analyze_signals(text)
        hidden = analyze_signals(text.replace("delve", "del\u200bve").replace("tapestry", "tapestr\u0443"))
        ids = lambda res: sorted(f.rule_id for f in res.findings)
        self.assertIn("lex.delve", ids(hidden))
        self.assertIn("lex.tapestry", ids(hidden))
        self.assertEqual(ids(plain), ids(hidden))
        self.assertGreaterEqual(hidden.artifacts.total, 2)
        self.assertEqual(plain.artifacts.total, 0)

    def test_rule_of_three_ignores_acronym_lists(self):
        pad = "Plain sentence about water. " * 30
        acr = analyze_signals(pad + "We compared CPU, GPU, and TPU. " + pad)
        words = analyze_signals(pad + "It was fast, cheap, and simple. " + pad)
        self.assertNotIn("rhet.rule-of-three", [f.rule_id for f in acr.findings])
        self.assertIn("rhet.rule-of-three", [f.rule_id for f in words.findings])

    def test_heavy_dash_use_is_a_finding(self):
        text = "The river \u2014 wide, brown \u2014 turned here \u2014 then slowed \u2014 and stopped. " * 8
        r = analyze_signals(text)
        self.assertIn("rhet.em-dash", [f.rule_id for f in r.findings])

    def test_findings_point_at_the_right_text(self):
        r = analyze_signals(common.read("ai", "ai_1.txt"))
        text = common.read("ai", "ai_1.txt")
        for f in r.findings:
            if f.text:
                self.assertEqual(text[f.start:f.end], f.text)

    def test_plain_writing_gets_a_caution(self):
        text = ("The dog ran to the gate. The cat sat on the mat. We saw a big red bus. It was a hot day. " * 8)
        r = analyze_signals(text)
        self.assertTrue(any("plain" in c.lower() for c in r.cautions))

    def test_custom_line_changes_the_band(self):
        from yodetect.calibration import Calibration
        r = analyze_signals(common.long_ai(), calibration=Calibration(95, 99, "test"))
        self.assertEqual(r.band, "below_line")
        self.assertEqual(r.calibration, "test")


if __name__ == "__main__":
    unittest.main()

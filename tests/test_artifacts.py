import unittest

from tests import common  # noqa: F401
from yodetect.artifacts import clean, scan


class ArtifactTests(unittest.TestCase):
    def test_zero_width_and_spaces_found_and_removed(self):
        text = "hello\u200b world\u00a0again\ufeff"
        report = scan(text)
        kinds = {i.kind for i in report.items}
        self.assertEqual(kinds, {"invisible", "unusual_space"})
        self.assertEqual(report.total, 3)
        self.assertEqual(clean(text), "hello world again")

    def test_lookalike_letter_inside_a_latin_word(self):
        text = "We d\u0435lve into it"          # Cyrillic small e
        report = scan(text)
        self.assertEqual(report.items[0].kind, "lookalike_letter")
        self.assertIn("column 5", report.items[0].examples[0])
        self.assertEqual(clean(text), "We delve into it")

    def test_a_whole_cyrillic_word_is_ordinary(self):
        self.assertEqual(scan("\u043f\u0440\u0438\u0432\u0435\u0442 world").total, 0)
        self.assertEqual(clean("\u043f\u0440\u0438\u0432\u0435\u0442"), "\u043f\u0440\u0438\u0432\u0435\u0442")

    def test_devanagari_joiners_are_ordinary_spelling(self):
        text = "\u0915\u094d\u200d\u0937"       # a conjunct written with a zero-width joiner
        self.assertEqual(scan(text).total, 0)
        self.assertEqual(clean(text), text)

    def test_line_and_column_are_reported(self):
        report = scan("first\nsecond \u200b here")
        self.assertIn("line 2, column 8", report.items[0].examples[0])


if __name__ == "__main__":
    unittest.main()

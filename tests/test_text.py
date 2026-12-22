import unittest

from tests import common  # noqa: F401
from yodetect.text import paragraphs, script_shares, sentences, words


class TextTests(unittest.TestCase):
    def test_abbreviations_and_decimals_do_not_end_sentences(self):
        s = sentences("Dr. Rai measured 3.5 km of the river, e.g. near Fig. 3. The result was clear. Was it?")
        self.assertEqual(len(s), 3)
        self.assertTrue(s[0].endswith("Fig. 3."))

    def test_words_keep_apostrophes_hyphens_and_nepali(self):
        self.assertEqual(words("It's a state-of-the-art plan, 12 weeks."), ["it's", "a", "state-of-the-art", "plan", "12", "weeks"])
        self.assertEqual(len(words("नेपाल सुन्दर छ")), 3)

    def test_paragraphs(self):
        self.assertEqual(len(paragraphs("one\n\ntwo\n\n\nthree")), 3)
        self.assertEqual(paragraphs(""), [])

    def test_script_shares(self):
        self.assertAlmostEqual(script_shares("hello world")["latin"], 1.0)
        self.assertGreater(script_shares("नेपाल सुन्दर देश")["devanagari"], 0.9)
        self.assertEqual(script_shares("123 !!!")["latin"], 0.0)


if __name__ == "__main__":
    unittest.main()

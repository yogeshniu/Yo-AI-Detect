import importlib.util
import unittest

from tests import common

spec = importlib.util.spec_from_file_location("make_corpus", str(common.ROOT / "tools" / "make_corpus.py"))
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)

PROSE = ("Small hydropower schemes convert the energy of falling water into electricity, and they do so with very little disturbance to the river. "
         "The design of the intake is the first decision, because it controls how much water reaches the turbine and how much sediment is kept out. "
         "A careful engineer will visit the site in more than one season before choosing the position of the weir.")


class CorpusToolTests(unittest.TestCase):
    def test_prose_is_kept_and_noise_is_dropped(self):
        self.assertTrue(mc.good_paragraph(PROSE))
        self.assertFalse(mc.good_paragraph("Q = 0.5 * A * v ** 2 where A = 12.5 and v = 3.4 m/s at 25 C and 101.3 kPa for a pipe of D = 0.4 m, " * 3))
        self.assertFalse(mc.good_paragraph("THIS IS A HEADING IN CAPITAL LETTERS THAT GOES ON AND ON FOR MANY WORDS. " * 6))
        self.assertFalse(mc.good_paragraph("Der Wasserbau ist ein wichtiges Gebiet der Ingenieurwissenschaften und wird an vielen Universitäten gelehrt. " * 4))
        self.assertFalse(mc.good_line("Table 3 shows the results of the measurements for each of the seven sites"))
        self.assertTrue(mc.good_line("The design of the intake is the first decision to be made in the project."))

    def test_year_hint(self):
        self.assertEqual(mc.year_hint("First published 1993. Copyright \u00a9 1993 by the authors. Reprinted 1999"), 1999)
        self.assertEqual(mc.year_hint("\u00a9 2024 Some Publisher"), 2024)
        self.assertIsNone(mc.year_hint("A book with no date anywhere on its first pages. Chapter 1"))

    def test_samples_are_built_and_spread(self):
        paras = [(i, PROSE) for i in range(1, 60)]
        samples = mc.build_samples(paras, 650)
        self.assertGreater(len(samples), 3)
        self.assertTrue(all(len(t.split()) >= 650 for _, t in samples))
        picked = mc.pick_evenly(samples, 3)
        self.assertEqual(len(picked), 3)
        self.assertLess(picked[0][0][0], picked[-1][0][0])

    def test_slug(self):
        self.assertEqual(mc.slug("Hydropower (Mosonyi) Vol II-A.pdf"), "Hydropower_Mosonyi_Vol_II_A_pdf")


if __name__ == "__main__":
    unittest.main()

import importlib.util
import unittest

from tests import common
from yodetect.bert import BertEngine, EngineUnavailable, leaning, make_chunks
from yodetect.text import words

HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


class ChunkTests(unittest.TestCase):
    def test_long_paragraph_is_cut_at_sentence_ends(self):
        para = " ".join(["This is a sentence with exactly nine words in it."] * 100)      # 1,000 words
        chunks = make_chunks(para, max_words=300)
        self.assertGreaterEqual(len(chunks), 4)
        for c in chunks:
            self.assertLessEqual(len(words(c)), 300)
            self.assertTrue(c.endswith("."))

    def test_tiny_paragraphs_are_joined(self):
        text = "Short one here.\n\nShort two here.\n\n" + " ".join(["word"] * 60)
        self.assertEqual(len(make_chunks(text, max_words=300, min_words=50)), 1)

    def test_a_short_last_paragraph_is_joined_without_losing_or_repeating_text(self):
        for n in (1, 2, 3):
            body = [" ".join(f"w{k}x{i}" for i in range(60)) + "." for k in range(n)]
            text = "\n\n".join(body + ["the short tail ends here."])
            got = " ".join(make_chunks(text)).split()
            self.assertEqual(got, text.split(), n)

    def test_no_words_lost(self):
        text = common.all_of("human")
        self.assertEqual(sum(len(words(c)) for c in make_chunks(text)), len(words(text)))


class EngineTests(unittest.TestCase):
    def test_leaning_bands(self):
        self.assertEqual(leaning(0.1), "leans_human")
        self.assertEqual(leaning(0.5), "uncertain")
        self.assertEqual(leaning(0.9), "leans_ai")

    def test_word_weighted_average_and_share(self):
        calls = []

        def predictor(texts):
            calls.append(len(texts))
            return [0.9 if "tapestry" in t.lower() else 0.1 for t in texts]

        short = "Tapestry " + " ".join(["word"] * 59) + "."
        long = " ".join(["plain"] * 180) + "."
        eng = BertEngine(predictor=predictor)
        r = eng.analyze(short + "\n\n" + long, min_words=40)
        self.assertEqual(r.status, "ok")
        self.assertEqual(len(r.chunks), 2)
        self.assertAlmostEqual(r.ai_probability, (0.9 * 60 + 0.1 * 180) / 240, places=3)
        self.assertAlmostEqual(r.share_ai_words, 60 / 240, places=3)
        self.assertEqual(r.leaning, "uncertain")                 # 0.30 is the edge of the undecided band
        self.assertEqual(calls, [2])

    def test_short_and_non_latin_text_are_declined_without_calling_the_model(self):
        def boom(texts):
            raise AssertionError("the model must not run")

        eng = BertEngine(predictor=boom)
        self.assertEqual(eng.analyze("Just a few words.").status, "insufficient_text")
        self.assertEqual(eng.analyze("नेपाल सुन्दर देश हो । " * 30).status, "unsupported_script")

    def test_sharply_disagreeing_pieces_get_a_warning(self):
        def predictor(texts):
            return [0.99 if i == 0 else 0.02 for i, _ in enumerate(texts)]

        text = " ".join(["first"] * 120) + ".\n\n" + " ".join(["second"] * 120) + ".\n\n" + " ".join(["third"] * 120) + "."
        r = BertEngine(predictor=predictor).analyze(text)
        self.assertEqual(len(r.chunks), 3)
        self.assertTrue(any("pieces disagree sharply" in c for c in r.cautions))
        calm = BertEngine(predictor=lambda t: [0.5] * len(t)).analyze(text)
        self.assertFalse(any("pieces disagree sharply" in c for c in calm.cautions))

    def test_the_trust_warning_is_always_present(self):
        r = BertEngine(predictor=lambda t: [0.5] * len(t)).analyze(common.all_of("human"))
        self.assertTrue(any("99.57%" in c for c in r.cautions))

    @unittest.skipIf(HAS_TORCH, "only meaningful when the optional libraries are missing")
    def test_missing_libraries_give_a_clear_error(self):
        with self.assertRaises(EngineUnavailable) as ctx:
            BertEngine().analyze(common.all_of("human"))
        self.assertIn("pip install", str(ctx.exception))


class WhyTests(unittest.TestCase):
    TEXT = ("The trigger sentence is here in this paragraph. " + "Another ordinary sentence with a few more plain words. " * 6).strip()

    def test_one_sentence_deciding_the_score_is_reported_as_unsure(self):
        r = BertEngine(predictor=lambda ts: [0.99 if "trigger" in t else 0.05 for t in ts]).analyze(self.TEXT)
        c = r.chunks[0]
        self.assertEqual(c.support, "fragile")
        self.assertIn("trigger", c.reasons[0].sentence)
        self.assertAlmostEqual(c.reasons[0].score_without, 0.05)
        self.assertIn("Unsure", c.explanation)
        self.assertEqual(r.leaning, "uncertain")          # not "leans_ai" on the strength of one sentence
        self.assertAlmostEqual(r.ai_probability, 0.99)    # the number itself is left as the model gave it

    def test_a_score_no_single_sentence_decides_keeps_its_leaning(self):
        r = BertEngine(predictor=lambda ts: [0.98 for _ in ts]).analyze(self.TEXT)
        self.assertEqual(r.chunks[0].support, "whole_piece")
        self.assertEqual(r.chunks[0].reasons, [])
        self.assertEqual(r.leaning, "leans_ai")

    def test_sentences_that_move_the_score_are_listed(self):
        r = BertEngine(predictor=lambda ts: [0.95 if "trigger" in t else 0.70 for t in ts]).analyze(self.TEXT)
        self.assertEqual(r.chunks[0].support, "several_sentences")
        self.assertEqual(len(r.chunks[0].reasons), 1)

    def test_low_pieces_and_explain_false_cost_nothing_extra(self):
        calls = []

        def predictor(ts):
            calls.append(len(ts))
            return [0.1 for _ in ts]

        r = BertEngine(predictor=predictor).analyze(self.TEXT)
        self.assertEqual((len(calls), r.chunks[0].support), (1, None))
        calls.clear()
        BertEngine(predictor=lambda ts: (calls.append(len(ts)), [0.99] * len(ts))[1]).analyze(self.TEXT, explain=False)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()

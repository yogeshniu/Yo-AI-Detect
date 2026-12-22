import os
import tempfile
import unittest

from tests import common
from yodetect.cli import main
from tests.test_cli import run


class ByFolderTests(unittest.TestCase):
    def test_per_book_breakdown(self):
        with tempfile.TemporaryDirectory() as d:
            for book, kind in (("book_a", "human"), ("book_b", "ai")):
                os.makedirs(os.path.join(d, book))
                text = common.long_human() if kind == "human" else common.long_ai()
                with open(os.path.join(d, book, "01.txt"), "w", encoding="utf-8") as f:
                    f.write(text)
            code, out, err = run("eval", "--human", d, "--by-folder")
            self.assertEqual(code, 0, err)
            self.assertIn("By folder", out)
            self.assertIn("book_a", out)
            # the machine-like book is listed first because it has a flagged text
            self.assertLess(out.index("book_b"), out.index("book_a"))


if __name__ == "__main__":
    unittest.main()

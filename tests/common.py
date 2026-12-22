import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
EXAMPLES = ROOT / "examples"


def read(kind, name):
    return (EXAMPLES / kind / name).read_text(encoding="utf-8")


def all_of(kind):
    return "\n\n".join(p.read_text(encoding="utf-8") for p in sorted((EXAMPLES / kind).glob("*.txt")))


def long_human():
    return all_of("human") + "\n\n" + all_of("human")       # about 1,260 words


def long_ai():
    return all_of("ai") + "\n\n" + all_of("ai")             # about 890 words

"""The BERT engine: a trained classifier from the Open-Detector project (MIT licence, LI YUANJI).

Model: https://huggingface.co/followsci/bert-ai-text-detector (BERT-base, about 440 MB, downloaded the first time it is used).
It was trained on English academic paragraphs and scores one paragraph at a time, so this module cuts a document into
paragraph-sized pieces, scores each, and reports every piece as well as a word-weighted average.

The heavy libraries (torch, transformers) are optional. Without them `BertEngine` raises `EngineUnavailable` and the
signals engine keeps working on its own.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

from .text import paragraphs, script_shares, sentences, words

MODEL_ID = "followsci/bert-ai-text-detector"
INSTALL_HINT = "The BERT engine needs extra libraries. Install them with:  pip install \"yo-ai-detect[bert] @ https://github.com/yogeshniu/Yo-AI-Detect/archive/refs/heads/main.zip\"  (or: pip install torch transformers)"


class EngineUnavailable(RuntimeError):
    """The engine cannot run here (missing libraries or model)."""


@dataclass
class Reason:
    sentence: str          # the sentence that was taken out
    score_without: float   # the piece's score without it
    drop: float            # how far the score fell


@dataclass
class Chunk:
    index: int
    preview: str
    words: int
    ai_probability: float
    support: Optional[str] = None   # only for pieces scored 0.5 or more: fragile | several_sentences | whole_piece
    reasons: List[Reason] = field(default_factory=list)
    explanation: str = ""           # the same in one plain sentence


def _short(s: str, limit: int = 180) -> str:
    return s if len(s) <= limit else s[:limit - 1] + "…"


def explain_chunks(chunks: List[Chunk], pieces: List[str], predict: Callable[[List[str]], List[float]]) -> List[float]:
    """Why did a piece score as AI-style? Take out one sentence at a time and score the rest.

    Fills `support` and `reasons` on every piece scored 0.5 or more, and returns, for each piece, the score to trust if no
    single sentence is allowed to decide it: for a fragile piece the lowest score reached, otherwise its own score.
    """
    cautious = [c.ai_probability for c in chunks]
    todo = []
    flagged = [c for c in chunks if c.ai_probability >= 0.5]
    for i, (c, piece) in enumerate(zip(chunks, pieces)):
        if c.ai_probability < 0.5:
            continue
        sents = sentences(piece)
        if len(sents) < 2:
            c.support = "fragile"          # one sentence is all there is to go on
            cautious[i] = 0.0
            continue
        todo.append((i, sents))
    variants = [" ".join(s[:k] + s[k + 1:]) for _, s in todo for k in range(len(s))]
    scores = predict(variants) if variants else []
    at = 0
    for i, sents in todo:
        c = chunks[i]
        got = [float(x) for x in scores[at:at + len(sents)]]
        at += len(sents)
        moved = sorted(((c.ai_probability - q, q, s) for s, q in zip(sents, got) if c.ai_probability - q >= 0.10), reverse=True)
        c.reasons = [Reason(_short(s), round(q, 4), round(d, 4)) for d, q, s in moved[:3]]
        if min(got) < 0.5:
            c.support = "fragile"
            cautious[i] = min(got)
        else:
            c.support = "several_sentences" if moved else "whole_piece"
    for c in flagged:
        c.explanation = why(c)
    return cautious


def why(c: Chunk) -> str:
    """One plain sentence saying what the score of a piece rests on. It describes the score, not who wrote the text."""
    if c.support == "fragile":
        if c.reasons:
            return (f"Unsure: one sentence decides this score. Without it the piece drops from {c.ai_probability:.0%} "
                    f"to {c.reasons[0].score_without:.0%}. Do not count it.")
        return "Unsure: the piece is a single sentence, too little to go on."
    if c.support == "several_sentences":
        return "These sentences push the score most; no single one decides it."
    if c.support == "whole_piece":
        return ("No single sentence decides it: taking any one out changes little. The score rests on the style of the whole "
                "piece, which the model cannot put into words.")
    return ""


@dataclass
class BertResult:
    engine: str = "bert"
    status: str = "ok"                      # ok | insufficient_text | unsupported_script
    model: str = MODEL_ID
    ai_probability: Optional[float] = None  # 0 to 1, word-weighted average over the pieces
    leaning: Optional[str] = None           # leans_human | uncertain | leans_ai
    share_ai_words: Optional[float] = None  # share of words in pieces scored 0.5 or more
    words: int = 0
    chunks: List[Chunk] = field(default_factory=list)
    cautions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


def leaning(p: float, ai_line: float = 0.70) -> str:
    return "leans_ai" if p >= ai_line else "leans_human" if p < 0.30 else "uncertain"


def make_chunks(text: str, max_words: int = 300, min_words: int = 50) -> List[str]:
    """Paragraph-sized pieces: long paragraphs are cut at sentence ends, tiny ones are joined to their neighbour."""
    pieces: List[str] = []
    for para in paragraphs(text):
        if len(words(para)) <= max_words:
            pieces.append(para)
            continue
        cur: List[str] = []
        count = 0
        for s in sentences(para):
            n = len(words(s))
            if cur and count + n > max_words:
                pieces.append(" ".join(cur))
                cur, count = [], 0
            cur.append(s)
            count += n
        if cur:
            pieces.append(" ".join(cur))
    merged: List[str] = []
    for p in pieces:
        if merged and len(words(merged[-1])) < min_words and len(words(merged[-1])) + len(words(p)) <= max_words:
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    if len(merged) > 1 and len(words(merged[-1])) < min_words and len(words(merged[-2])) + len(words(merged[-1])) <= max_words:
        tail = merged.pop()                      # pop first: afterwards [-1] is the piece the tail belongs to
        merged[-1] = merged[-1] + " " + tail
    return merged


class BertEngine:
    engine_id = "bert"
    default_model = MODEL_ID
    revision: Optional[str] = None
    max_tokens = 512
    ai_line = 0.70          # score at or above which a text is reported as leaning AI-style
    trust_note = (
        "This classifier was trained on English academic paragraphs. Its published 99.57% accuracy comes from the authors' "
        "own test set. On other kinds of writing, and on writers it was not trained on, it can be wrong with high confidence.")

    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None, batch_size: int = 8,
                 predictor: Optional[Callable[[List[str]], List[float]]] = None) -> None:
        """`predictor` lets tests (or other models) replace the real network: it maps a list of texts to P(AI) values."""
        self.model_name = model_name or self.default_model
        self.device = device
        self.batch_size = batch_size
        self._predictor = predictor

    def _load(self) -> Callable[[List[str]], List[float]]:
        if self._predictor is not None:
            return self._predictor
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on the machine
            raise EngineUnavailable(INSTALL_HINT) from exc
        rev = self.revision if self.model_name == self.default_model else None
        try:
            tok = AutoTokenizer.from_pretrained(self.model_name, revision=rev)
            model = self._build(self.model_name, rev)
        except Exception as exc:  # network, disk, wrong name
            raise EngineUnavailable(f"The model '{self.model_name}' could not be loaded: {exc}") from exc
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()

        def predict(texts: List[str]) -> List[float]:
            out: List[float] = []
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i:i + self.batch_size]
                enc = tok(batch, return_tensors="pt", truncation=True, max_length=self.max_tokens, padding=True).to(device)
                with torch.no_grad():
                    out.extend(self._probabilities(model, enc))
            return out

        self._predictor = predict
        return predict

    def _build(self, name: str, revision: Optional[str]):
        from transformers import AutoModelForSequenceClassification
        return AutoModelForSequenceClassification.from_pretrained(name, revision=revision)

    def _probabilities(self, model, enc) -> List[float]:
        import torch
        return [float(p[1]) for p in torch.softmax(model(**enc).logits, dim=-1)]     # label 1 = AI-generated

    def analyze(self, text: str, min_words: int = 40, explain: bool = True) -> BertResult:
        res = BertResult(engine=self.engine_id, model=self.model_name)
        toks = words(text or "")
        res.words = len(toks)
        res.cautions.append(self.trust_note)
        if toks and script_shares(text)["latin"] < 0.7:
            res.status = "unsupported_script"
            res.cautions.append("Most of this text is not in the Latin alphabet, and the model only knows English. No estimate is given.")
            return res
        if len(toks) < min_words:
            res.status = "insufficient_text"
            res.cautions.append(f"The text has {len(toks)} words. At least {min_words} are needed for one paragraph.")
            return res
        pieces = make_chunks(text)
        predict = self._load()
        probs = predict(pieces)
        total = sum(len(words(p)) for p in pieces) or 1
        for i, (p, pr) in enumerate(zip(pieces, probs), 1):
            res.chunks.append(Chunk(i, p if len(p) <= 90 else p[:87] + "…", len(words(p)), round(float(pr), 4)))
        res.ai_probability = round(sum(c.ai_probability * c.words for c in res.chunks) / total, 4)
        res.share_ai_words = round(sum(c.words for c in res.chunks if c.ai_probability >= 0.5) / total, 4)
        res.leaning = leaning(res.ai_probability, self.ai_line)
        if explain:
            cautious = explain_chunks(res.chunks, pieces, predict)
            firm = sum(q * c.words for q, c in zip(cautious, res.chunks)) / total
            if res.leaning == "leans_ai" and leaning(firm, self.ai_line) != "leans_ai":
                res.leaning = "uncertain"
                res.cautions.append(
                    f"Unsure: the overall score depends on single sentences. Without them it would be about {firm:.0%}, "
                    "so it is not reported as leaning AI-style.")
        probs = [c.ai_probability for c in res.chunks]
        if len(probs) > 1 and max(probs) >= 0.9 and min(probs) <= 0.1:
            res.cautions.append(
                "The pieces disagree sharply (some above 90%, some below 10%). A single high piece is not a finding: short, formulaic or "
                "list-like paragraphs, such as affirmations or boilerplate, can be scored as AI-style even in text written by a person. "
                "In a first real-world test, two paragraphs of a pre-2023 personal essay by a human writer were scored 98% and 99%.")
        if len(toks) < 150:
            res.cautions.append("Short sample (under 150 words): one paragraph is a thin basis for any conclusion.")
        return res

# Yo AI Detect

**Explainable writing signals, an optional trained model, and a tool that measures how often they wrongly accuse a human.**

This is a fork of [lynote-ai/ai-text-detector](https://github.com/lynote-ai/ai-text-detector), rebuilt with ideas from
[SignsOfAI](https://github.com/peopleworks/SignsofAI) and [Open-Detector](https://github.com/Imalwayshere/Open-Detector) (see [NOTICE.md](NOTICE.md)).

> **It cannot tell you who wrote a text.** Nothing can, reliably. Published studies find detectors flag the English essays of
> second-language writers far more often than others, and most machine-written text goes unnoticed. Use this to look closely at
> writing, never as proof about a person.

## What it does

| Engine | What it is | Needs |
|---|---|---|
| **signals** (default) | A catalogue of 94 stock words and phrases plus sentence rhythm, each finding shown with evidence and a suggested fix. Rules that people use at ordinary rates are shown but not counted | Python only, no downloads |
| **bert** (optional) | The trained classifier from Open-Detector, run paragraph by paragraph. English academic text | `pip install "yo-ai-detect[bert] @ https://github.com/yogeshniu/Yo-AI-Detect/archive/refs/heads/main.zip"` and a 438 MB model, downloaded on first use |
| **both** | Shows the two side by side and says plainly whether they agree. It never merges them into one number | the above |

Also:

- **`yo-detect clean`** finds hidden characters (zero-width spaces, direction marks) and look-alike letters from other alphabets, and restores the text.
- **`yo-detect eval`** measures the engines on **your own** folders of texts. The number to read first is how many of your *human* texts get flagged.
- **`tools/make_corpus.py`** builds a folder of known-human samples from PDF books you already have (pre-2022 only, English prose only, duplicates removed), for `eval --by-folder`.

## Install

```bash
pip install -e .                # signals engine only
pip install -e ".[bert]"        # also the BERT engine (torch and transformers)
```

Python 3.9 or newer.

Two more trained models can be run the same way (same libraries; downloaded on first use):

```
yo-detect analyze essay.txt --engine desklib      # 1.7 GB, the best of the three in our test
yo-detect analyze essay.txt --engine all          # signals, BERT, desklib and e5 side by side
```

desklib is [desklib/ai-text-detector-v1.01](https://huggingface.co/desklib/ai-text-detector-v1.01) (MIT) and e5 is
[MayZhou/e5-small-lora-ai-generated-detector](https://huggingface.co/MayZhou/e5-small-lora-ai-generated-detector) (MIT).
Model results come with reasons: the piece is scored again without each sentence in turn, and if one sentence decides the score it is
reported as unsure.

## Use

```bash
yo-detect analyze essay.txt                       # explainable signals
yo-detect analyze essay.txt --format markdown     # or json
yo-detect analyze essay.txt --engine both         # add the BERT classifier
cat essay.txt | yo-detect analyze                 # standard input works
yo-detect clean essay.txt -o essay-clean.txt      # remove hidden characters
```

```python
from yodetect import analyze

result = analyze(open("essay.txt", encoding="utf-8").read())
s = result.signals
print(s.score, s.band, s.reading_given)            # reading_given is False for texts under 649 words
for rule in s.strongest():
    print(rule.message, rule.count, rule.suggestion)
```

### What the result says

- **Index 0 to 100.** From the weighted tells per 100 words, and from how even the sentence lengths are.
- **A line at 30.** At most 5% of 296 human-written texts reached it when the SignsOfAI authors measured *their* engine on research
  articles, encyclopedia entries and learner essays. This is a port of the method, not a copy of their measurement, so run `eval` on your own texts.
- **No reading under 649 words.** That is the shortest text their rate was measured on. Below it you get the tells, not a verdict.
- **Not scored:** non-Latin scripts such as Nepali or Hindi (the rules are for English), and texts under 80 words.
- **Plain writing is flagged.** The report warns when the style is plain and short-sentenced, which is exactly what detectors wrongly flag.

## Measure it on your own texts

Put texts you *know* are human-written in one folder, and machine-written ones in another:

```bash
yo-detect eval --human my-human-texts/ --ai my-ai-texts/ --engine both
yo-detect eval --human my-human-texts/ --save-calibration line.json     # then: yo-detect analyze x.txt --calibration line.json
```

It reports how many human texts were flagged (with a 95% range), how many machine texts were caught, the separation between them (AUC),
and a suggested line for your data. With fewer than about 75 human texts, even zero flagged cannot show a rate under 5%, and it says so.

## Measured so far

One local test on **302 samples (about 700 words each) from 48 pre-2022 engineering books** by human authors, made with `tools/make_corpus.py`
(books skipped: scanned, no readable year, duplicates). The text itself is copyrighted and stays on the machine; only these numbers are kept.

| | Whole samples flagged | Paragraph level |
|---|---|---|
| Signals engine (line 30) | **0 of 299** (95% range 0% to 1.3%); highest score 26.7 | not applicable |
| BERT engine (line 70) | **0 of 299** (95% range 0% to 1.3%) | **103 of 2,136 paragraphs (4.8%) scored 90% or higher as AI-style**, in 70 of 299 samples (23%) |

- The BERT paragraph false alarms are not evenly spread. They gather in committee-written standards and specifications, and in policy and
  management reports with generic institutional language (in one such report, 31% of paragraphs). 28 of the 47 books have at least one.
- So: never treat a single high paragraph as a finding. Look at the whole text, and at the type of writing.
- These are professionally edited technical books, so the second test below looks at other kinds of writing.

### Essays and papers

**422 samples** of human writing, all from before 2022: 226 learner essays from the [PELIC](https://zenodo.org/records/3991977) corpus
(University of Pittsburgh; Arabic, Korean, Chinese, Japanese, Spanish and Turkish speakers; 250 to 900 words), 91 samples from 40 CC BY
papers by Nepal-based authors (2014 to 2021; their first language was not checked), and 105 samples of US student writing. The texts
were deleted after the run and are not part of this repository.

| Human texts flagged | Signals engine (line 30) | BERT engine (line 70) |
|---|---|---|
| All samples | **13 of 421 = 3.1%** (95% range 1.8% to 5.2%) | **0 of 422** (95% range 0% to 0.9%) |
| Learner essays | 12 of 225 (highest score 42.0) | 0 of 226 (highest 6.3%) |
| Nepal-authored papers | 0 of 91 (highest 28.5) | 0 of 91 (highest 67.3%) |
| US student writing | 1 of 105 (highest 34.4) | 0 of 105 (highest 38.8%) |

- BERT scored **108 of 1,976 paragraphs (5.5%) 90% or higher**, in 68 of the 422 samples, although no whole sample was flagged.
- For at most 5% false flags on this data, the line would be about **28** (signals) and **19%** (BERT). These come from human texts only:
  with no machine texts in the run, they say nothing about how much machine writing would be missed at those lines. The defaults are unchanged.
- The signals results for learner essays are **below the engine's 649-word reading floor** (this run used `--min-words 250`), so they are
  a warning, not a calibration.
- PELIC learners studied in the US and none speaks Nepali. Nepali students' essays are still untested.

### Three trained models compared

**570 texts**, the same for each model: 150 learner essays (PELIC), 70 samples of papers by Nepal-based authors, 150 human and 200
machine texts from the [MAGE](https://huggingface.co/datasets/yaful/MAGE) test set.

| Flagged at 70% | BERT | desklib | e5 |
|---|---|---|---|
| Learner essays (150 human) | 0 | 8 | **92** |
| Nepal-authored papers (70 human) | 0 | 0 | 9 |
| MAGE human (150) | 0 | 6 | 50 |
| MAGE machine (200) | **4** | 189 | 179 |

- **desklib** is the only one that both caught most machine text and rarely accused people. It is reported as leaning AI-style only from
  **92%**: there it flags 4 of 370 human texts (1.1%) and catches 179 of 200 machine texts. That line was chosen on these same texts,
  so expect it to do somewhat worse on new ones. 5.1% of human *paragraphs* still scored 90% or higher.
- **BERT** almost never accused anyone here, and missed almost all of the machine text. A low BERT score means very little.
- **e5 should not be used to judge people.** It is in the command line for comparison and left out of the website.
- MAGE holds text from older AI models. On three texts written by a 2026 model, desklib scored 100%, 20% and 33%.

Figures published above were measured before a fix to how a very short last paragraph was joined (it could drop one piece and repeat
another), so the BERT numbers there may be slightly off.

## Honest limits

- A low index tells you very little: in the SignsOfAI benchmark about three in four machine-written texts were missed.
- The BERT model's published 99.57% accuracy is the authors' own test on English academic paragraphs. Check it on writing like yours.
- Edited, paraphrased or newer-model text is often missed. Careful human writing is sometimes flagged.
- Nothing here is evidence of misconduct. Compare with earlier writing, ask about drafts and sources, and keep a person in charge.

## Tests

```bash
python -m unittest discover -s tests -t .          # or: make test
```

The tests use a stand-in for the BERT model, so they run offline and fast. The real model is only needed to use the `bert` engine.

## Website tool

The same signals engine runs in the browser at <https://yogeshsn.com.np/ai-writing-signals/>, written in JavaScript from the same rule pack
(`python tools/export_web.py <path>` regenerates the website's rule file from this repository).

The BERT model is too big for a web page, so the website tool can use **your** copy instead:

```bash
pip install "yo-ai-detect[bert] @ https://github.com/yogeshniu/Yo-AI-Detect/archive/refs/heads/main.zip"
yo-detect serve                       # listens on 127.0.0.1:8765 only; leave it running
```

Then open the website tool, expand "Optional: add the BERT model", and press Connect. Your text goes only to your own computer. Only the
website addresses you allow (`--allow-origin`) can read the answers, and nothing is stored. Some browsers (Safari) block pages from reaching your computer.

## Licence

MIT. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).

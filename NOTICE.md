# Notice and credits

Yo AI Detect combines ideas and material from three MIT-licensed projects. Each licence requires its copyright notice to stay with
the parts taken from it, so they are listed here and in `LICENSE`. Thank you to all three authors.

| Project | Author | What was used |
|---|---|---|
| [SignsOfAI](https://github.com/peopleworks/SignsofAI) | Pedro Hernández, PeopleWorks | The English rule pack in `src/yodetect/data/rules.en.json` (trimmed; adapted from `rules.en.json`), the scoring method (weighted density through a logistic curve, rhythm scored separately, rules at human rates left out of the score), the character-scan idea, the 649-word floor and the false-positive method |
| [Open-Detector](https://github.com/Imalwayshere/Open-Detector) | LI YUANJI | The optional BERT engine (`src/yodetect/bert.py`) loads their published model `followsci/bert-ai-text-detector` (MIT) and follows the usage shown in their `example_usage.py`. The model is downloaded by the user at run time. It is not stored in this repository |
| [ai-text-detector](https://github.com/lynote-ai/ai-text-detector) | Open Source Contributors (Lynote) | The starting point of this fork: the repository layout, command-line idea and the list of stock phrases that seeded the first version. Its Lynote production model pipeline, branding and agent-skill files were removed |

Everything else (the text tools, the engine code, the report, the evaluation tool, the tests and this documentation) was written for this fork.

Not copied: the "humanizer" service that Open-Detector promotes. This project does not help text avoid detection.

## Models downloaded at run time (not included here)

- desklib/ai-text-detector-v1.01, MIT licence, by Desklib.
- MayZhou/e5-small-lora-ai-generated-detector, MIT licence, by MayZhou.

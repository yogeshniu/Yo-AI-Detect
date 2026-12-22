# Contributing

Keep the project small, explainable and honest.

1. `pip install -e .` then `make test` (the suite is `unittest`, no extra packages).
2. If you change a rule, a weight or the scoring, say why, and show what `yo-detect eval` gives on texts you know are human.
3. If you change the signals engine, change `assets/js/tools/aisignals.js` on the website to match, and compare the two on the example texts.

Good contributions: false-positive examples (human texts that get flagged), better evidence with tests, rules for other languages
(measured, not guessed), clearer wording for non-experts.

Please avoid: claims of certainty, features that help people accuse others, hidden network calls, features that help text avoid detection,
and heavy dependencies without a strong reason.

# Sukoon Signals 🌿

**Privacy-first bilingual (Roman Urdu + English) digital-wellbeing text
analytics for e-therapy research.**

Most Pakistanis who write about how they feel online do it in Roman Urdu —
a language with no standard spelling (*nahi/nai/nhi*, *bohat/boht/bht*) and
almost no wellbeing NLP tooling. Sukoon Signals explores what responsible,
inspectable, local-first emotional-tone analysis looks like for that
language, alongside an English emotion model.

> **This is a research prototype, not a medical device.** It does not
> diagnose, screen, treat, or detect crises. Sentiment/emotion labels are
> properties of text samples, not of people. The safety layer (below) is a
> transparent phrase matcher that surfaces human support resources — it is
> not crisis detection. See [docs/ethics_and_safety.md](docs/ethics_and_safety.md).

## Results (verified run, held-out test sets)

| Task | Data | Test macro-F1 | Test accuracy |
| --- | --- | --- | --- |
| Roman Urdu sentiment (Negative/Neutral/Positive) | 33,580 train / 4,106 test | **0.7084** | 0.7165 |
| English emotion (sadness/joy/love/anger/fear/surprise) | 16,000 train / 1,989 test | **0.8448** | 0.8894 |

- Models: TF-IDF word (1–2 grams) + character (3–5 grams) linear models.
  Logistic regression beat ComplementNB on validation macro-F1 for both
  tasks (0.6895 vs 0.6667; 0.8712 vs 0.8450), so it shipped for both.
- Character n-grams are load-bearing for Roman Urdu spelling variation;
  a variant-normalisation layer (`src/textnorm.py`) collapses common
  spellings before vectorisation.
- **Failure slices are published, not hidden:** Roman Urdu texts
  containing negation drop to macro-F1 **0.5338** (n=381) and long texts
  (≥25 words) to **0.5587**, versus 0.7084 overall. Negation scope and
  mixed-emotion long posts are the known weaknesses.
- Exact-duplicate texts leaking across dataset splits were counted and
  removed before evaluation (41 Roman Urdu test rows, 11 English), so
  scores cannot be inflated by memorised strings.
- Full generated report with per-class metrics and confusion matrices:
  [docs/results.md](docs/results.md).

![Roman Urdu confusion matrix](docs/assets/confusion_roman_urdu_sentiment.png)

## Safety and privacy by design

- **No storage:** the API is stateless; submitted text is processed in
  memory, never logged or written to disk.
- **Safety before analysis:** explicit distress phrases in English or
  Roman Urdu bypass the classifier and return Pakistani support resources
  (Umang 0311-7786264, Taskeen 0316-8275336, Rozan 0800-22444,
  Sehat Tahaffuz 1166, Rescue 1122). Numbers checked December 2026;
  hours can change.
- **Explainable:** every prediction lists its top contributing features
  (TF-IDF × coefficient), e.g. `word:udaas (+0.394)`,
  `word:bhi nahi (+0.204)` for a negative Roman Urdu sentence.
- **Local-first:** small joblib models run on a laptop; no third-party
  API ever sees user text — essential where stigma makes confidentiality
  a precondition for seeking support.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.ingest    # download + validate public datasets, dedupe leakage
python -m src.train     # compare models on validation, evaluate once on test
python -m src.report    # regenerate docs/results.md + charts
pytest -q               # 7 tests

uvicorn src.api:app --reload     # API at http://127.0.0.1:8000/docs
streamlit run app.py             # interactive demo
```

Example API call:

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H 'Content-Type: application/json' \
  -d '{"text": "aaj bohat udaas mehsoos kar raha hoon, neend bhi nahi aayi",
       "task": "roman_urdu_sentiment"}'
# -> label Negative (0.735), top features word:udaas, word:mehsoos kar, ...
```

## Architecture

```
public datasets ──> ingest (validate, normalize, dedupe leakage)
                ──> train (TF-IDF word+char, logreg vs ComplementNB,
                           validation selection, single test evaluation,
                           failure-slice analysis)
                ──> artifacts/*.joblib + metrics.json
                ──> report (docs/results.md, confusion charts)
runtime: text ──> safety phrase check ──> resources (if distress phrase)
              └─> normalize ──> model ──> label + probabilities +
                                          top contributing features
```

## Data

Downloaded at ingest time, not redistributed in this repo:

- Roman Urdu sentiment: `ayeshasameer/roman-urdu-sentiment-analysis`
  (Hugging Face, MIT as tagged) — 41k social-media texts.
- English emotion: `dair-ai/emotion` (Hugging Face; see dataset card) —
  20k texts, 6 emotion labels.

Both carry labelling noise and demographic skew; results describe those
datasets, not Pakistani users in general.

## Limitations and roadmap

- Probabilities are uncalibrated ranking scores (the English model can be
  overconfident on obvious keywords); calibration on validation is next.
- Negation handling is implicit; explicit negation-scope features or a
  small transformer fine-tune (e.g. a multilingual encoder) are the
  obvious comparisons — weighed against explainability and on-device size.
- No journaling/clinical validation; any real deployment needs clinical
  partnership, ethics review, subgroup fairness audits, and a staffed
  human escalation protocol (see ethics doc).
- Roadmap: on-device journaling-trend analytics with user-held data,
  code-switch-aware tokenisation, clinician-in-the-loop error review.

## Why this project?

Built as portfolio evidence for interdisciplinary study at the intersection
of cyberspace behaviour, e-therapy, and responsible AI: low-resource
language NLP, privacy engineering, explainability, and safety design —
with honest metrics and published failure modes.

## Transparency

Built with AI assistance; design decisions, metrics, and limitations are
documented so the work can be interrogated and reproduced end-to-end.
`docs/personalisation_checklist.md` lists what the author must run,
extend, and be able to explain before presenting it as their own.

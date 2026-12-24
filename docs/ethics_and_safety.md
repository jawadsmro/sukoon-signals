# Ethics, privacy, and safety design

This project sits next to mental health, so the design constraints come
first and the model second. It is a research prototype for understanding
emotional expression in Roman Urdu / English online text — relevant to
cyberspace behaviour and e-therapy *research* — and it is deliberately
**not** any of the following:

- a diagnostic or screening instrument,
- a therapy or counselling agent,
- a crisis / self-harm detector,
- a monitoring tool for other people's messages.

## Design decisions

1. **No storage of user text.** The API is stateless; submitted text is
   processed in memory, never logged, never written to disk. A wellbeing
   tool that builds a database of people's worst moments is a liability,
   not a feature.
2. **Safety before analysis.** Explicit distress phrases (English and
   Roman Urdu) bypass the classifier entirely and return human support
   resources for Pakistan (Umang, Taskeen, Rozan, 1166, Rescue 1122).
   The matcher is a transparent phrase list (`src/safety.py`), because
   presenting a sentiment model as crisis detection would be dishonest
   and dangerous. It will miss indirect expressions; that limitation is
   stated wherever the feature is described.
3. **Explainability by construction.** Linear TF-IDF models expose the
   exact features behind every prediction. In a wellbeing context, a
   black-box score a clinician or researcher cannot interrogate is not
   acceptable; a slightly weaker, inspectable model is the right trade.
4. **Labels are not states.** "Negative sentiment" and "sadness" are
   properties of a text sample in a public dataset, not of a person.
   The UI wording says "predicted tone", never "you are depressed".
5. **Local-first inference.** Models are small joblib files that run on a
   laptop. No third-party API sees the text — important where stigma
   makes confidentiality a precondition for seeking support at all.
6. **Failure slices are published.** Negation, code-switching, and short
   texts underperform; `docs/results.md` quantifies this instead of
   reporting only headline accuracy.

## What a real deployment would additionally require

- Clinical partnership and ethics-board review before any user-facing use.
- Validation on the actual target population and text type (journaling
  is not social-media text), with subgroup fairness audits.
- A human escalation protocol staffed by trained counsellors; automated
  resource lists are a floor, not a protocol.
- Informed consent, data-minimisation review, and a deletion path even
  though the prototype stores nothing.
- Ongoing monitoring for language drift and adversarial misuse
  (e.g. screening employees or students — a use this project rejects).

## Data provenance

Public datasets downloaded at ingest time and not redistributed here:
Roman Urdu sentiment (`ayeshasameer/roman-urdu-sentiment-analysis`, MIT as
tagged) and English emotion (`dair-ai/emotion`; see its dataset card).
Both carry labelling noise and demographic skew; results describe those
datasets, not Pakistani users in general.

---
name: ml-feature-evaluator
version: 3.0.0
date: 2026-12-23
author: wan-huiyan
description: >
  Checks whether a candidate model feature was known at prediction time, before anyone builds it
  into the pipeline. Use when the user asks "Should we add X to the model?", "Is this
  feature/column/field worth integrating?", "Evaluate whether adding [data source] improves our
  model", "Does this new table/CRM field/data feed have predictive value?", "Feature worth it?",
  "Signal or noise?", "Add this to the pipeline?", "Run a go/no-go analysis on this candidate
  feature", "Assess whether [field] leaks or has real predictive power", "Was this known at
  prediction time?", "We have a coverage gap, would adding [source] help?", "Is the incremental
  value worth the engineering cost?", "Expand this categorical into more buckets?", "Break our top
  feature into sub-categories?", "Which of these two data sources should we use?", "This new feed
  overlaps with what we have", "I just got access to a new engagement/demographic/financial
  table", "This column has lots of NULLs but looks predictive", or whether a real-time, free-text
  or high-cardinality ID field is worth using. Not for model selection, tuning, deployment, code
  review, bug fixing, tests, training window length (ml-training-window-assessor) or triaging a
  long field list (client-signal-triage).
---

# ML Feature Evaluator

One question first: **was this field known at prediction time?** A field that was written, or
overwritten, after the moment the model has to decide will look excellent in testing and fail in
use. Answer this before measuring how much the field helps.

Evaluate one candidate field or data source at a time.

## 1. Fix the two dates

- **Prediction time:** the moment the model scores a row (`target_date`, signup plus 7 days, order
  placed). Ask if it is not clear. Do not guess.
- **Written-at time:** when the stored value was written. Not when the row was created.

## 2. Find out what kind of table holds the field

| Type | What it keeps | What to use |
|------|---------------|-------------|
| **Current-state snapshot** (CRM tables often are) | one row per entity, latest state only | usable only if every last write is before its prediction |
| **Event log / append-only** | one row per event, never changed | events with `event_date <= prediction time` |
| **Versioned history** (SCD2, CDC, audit) | one row per change, with validity dates | the version valid at prediction time |

If any snapshot row was written after its prediction, the field is **NO-GO as stored**. Do not
drop or blank the late rows: which rows were rewritten can depend on the outcome, so the gap
itself leaks. Rebuild the value from a history.

A naming convention is not proof. Run the duplicate-key query in `references/temporal-safety.md`
to see whether a table is upserted or appended. Look for a history table before settling for a
snapshot.

## 3. Run the date check

Export the prediction dates and the field's values with their write dates, then run the script
that ships with this skill (Python 3, standard library only):

```bash
python3 "${CLAUDE_SKILL_DIR}/scripts/check_known_at.py" \
  --predictions predictions.csv \
  --values values.csv --written-at updated_at
```

`predictions.csv` has `entity_id, predicted_at`. `values.csv` has `entity_id, value` and the
written-at column. It decides from dates only.

| Exit | Meaning | What to do |
|------|---------|------------|
| 0 | every entity with a value had one before its prediction | go to step 4. If it says values were rewritten later, train on the as-of value |
| 1 | some predictions only have a value written later | **NO-GO as stored.** Rebuild as of prediction time from a history, or drop it |
| 2 | could not check | get the missing dates. Never report this as a pass |

`--written-at created_at` (or `inserted_at`) is refused, because an upsert keeps `created_at` and replaces the value.
Pass `--never-updated` only after you have confirmed that rows are only inserted.
A time of exactly 00:00:00 is read as a date with no time. A blank value is not a value.

## 4. Check what dates cannot show

- A date column may not mean what it says. "Last modified" records the latest touch. Check the
  order against related events.
- Leakage is relative to the label. An odd order between two intermediate events is not leakage
  unless one is after the label.
- A field can be written in time and still be the outcome in disguise, when it only exists because
  the outcome is already decided (for example attendance at an event only buyers are invited to).
- Full-dataset statistics (scaling, target encoding) computed before the train/test split leak too.
- A very strong gradient (more than 10x between categories) is a reason to look again.

The nine-point version is in `references/temporal-safety.md`.

## 5. Report

Give one of **KNOWN**, **LEAK** or **COULD NOT CHECK**, the counts behind it, the column used as
written-at time, and what you did not check.

## If the question is also "is it worth adding?"

Only after KNOWN. Read `references/value-diagnostic.md` and run it: data quality (Q0), outcome
gradient, coverage gaps, gain ratio, conditional mutual information, incremental CV AUC, SHAP
interactions and permutation importance, then the GO / NO-GO / DEFER table. If the result is GO,
follow `references/implementation.md`. Its fresh-agent review of the plan is **mandatory**.
Libraries and papers are in `references/tools-and-references.md`.

## Related skills

- `client-signal-triage`: a list of many candidate fields. Triage first, then check the ones that
  pass here one at a time.
- `ml-training-window-assessor`: "can we train on more history?"

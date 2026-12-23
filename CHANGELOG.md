# Changelog

## ml-feature-evaluator 3.0.0 (2026-12-23)

- The skill now asks one question first: was this field known at prediction time? It ships
  `scripts/check_known_at.py`, which decides from dates only, and a planted-leak proof on public data.
- The value diagnostic (Q0-Q10), decision table, implementation plan and mandatory review moved to
  `references/`. No step was removed.
- A `created_date` on an upserted table is no longer described as acceptable as a temporal gate.
- Added `client-signal-triage` 1.2.0 and `ml-training-window-assessor` 3.1.0 as plugins here.
- The demo page now shows its two failed criteria, leaves out `payment_type` (only known after the
  trip) and is labelled as made-up numbers.

## ml-training-window-assessor 3.1.0 (2026-12-23)

- Fixed: the PSI snippet binned each sample over its own range, so a pure shift scored 0.
- Fixed: a target date whose label window starts before outcomes were recorded no longer counts.
- Fixed: the valid-months example is now the output of `scripts/valid_months.py`.
- Removed the all-or-nothing rule for drifted data and the paper cited for it, which is not about
  training windows.

## ml-feature-evaluator, earlier versions

| Version | Changes |
|---------|---------|
| 2.3.1 | NULL-bucket stratification extended to tenure-encoded features |
| 2.3.0 | Post-outcome event filter, NULL-bucket stratification, upsert vs append check, multi-feature bundle table |
| 2.2.0 | Snapshot / event-log / versioned-history classification, dual-source strategy, bug checklist, triage handoff |
| 2.1.0 | Trigger description, eval suite, composability metadata |
| 2.0.0 | SHAP interactions (Q9), permutation importance (Q10), drift monitoring |
| 1.1.0 | Thresholds tied to published sources, limitations section |
| 1.0.0 | First release |

# Temporal safety checklist

The full list behind the check in `../SKILL.md`.

Before recommending integration, check for temporal leakage — using future information to predict present outcomes.

1. **Classify the source into one of three types** before designing temporal guards:

   | Type | Description | Temporal Guard Strategy |
   |------|-------------|------------------------|
   | **Current-state snapshot** | One row per entity, latest state only. CRM tables (Salesforce, HubSpot) are often this. | Gate with date columns (`decision_date <= target_date`). Intermediate states are lost, and which rows end up blank can depend on the outcome: see Q6-pre in `value-diagnostic.md` and prefer a history table. |
   | **Event log / append-only** | One row per event, immutable once written. Behavioral tracking, application logs. | Filter by `event_date <= target_date`. No state reconstruction needed. |
   | **Versioned history** | Multiple rows per entity with validity windows. SCD Type 2, CDC, changelogs, audit tables. | Range query: `valid_from <= target_date AND (valid_to IS NULL OR valid_to > target_date)`. Provides exact point-in-time state. |

   A field showing "Accepted" today may not have been "Accepted" at a historical training date. Snapshot tables cannot reconstruct intermediate states; versioned history tables can. **Always check whether a versioned history source exists for the same data before relying on snapshot temporal guards** — information gain measurements from snapshot data may be understated due to guard-induced information loss.

   **Verify the classification with a dedup query before trusting `created_date` / `modified_date` as a temporal gate.** Naming conventions are unreliable — the same ingestion tooling may produce upsert-mode for one SF entity and append-mode for another. Run:

   ```sql
   SELECT
     (SELECT COUNT(*) FROM table) AS total_rows,
     (SELECT COUNT(*) FROM (SELECT <pk_column>, COUNT(*) c FROM table GROUP BY 1 HAVING c > 1)) AS pk_dupes,
     (SELECT COUNT(*) FROM (SELECT <natural_key_cols>, COUNT(*) c FROM table GROUP BY <natural_key_cols> HAVING c > 1)) AS natural_key_dupes
   ```

   Interpret:
   - `pk_dupes = 0` AND low `natural_key_dupes` → **upsert-mode**; `created_date` = original record creation date (status updates overwrite in place). It does not say when the current value was written, so it is not a temporal gate for a field that gets updated.
   - `pk_dupes > 0` → **append-mode** (changelog); `created_date` on each row = change-event timestamp. Gate semantics are historically precise.
   - Document the finding in the feature SQL comment so the next reviewer doesn't re-ask.

   See sister skill: `sf-bq-upsert-verify-before-createddate-gate` for the full verification protocol with SQL templates and regression-guard assertion.

   When both a snapshot and versioned source exist for the same entity, consider a **dual-source strategy**: use the versioned source for training (exact historical state) and the snapshot for serving (real-time current state). This is safe when serving always uses `target_date = today`, where the snapshot's current state IS the correct point-in-time state. Document the asymmetry explicitly so future developers understand why training and serving SQL differ.

2. **Are there date columns that can serve as temporal guards?** Look for `decision_date`, `created_date`, `modified_date`, `status_change_date`. Gate feature visibility on `date_column <= target_date`. A creation date only works if rows are never updated. For versioned history sources, use the validity window columns instead (`valid_from`/`valid_to` or equivalent).

3. **Do the date columns mean what they say?** "Last modified" dates often record the most recent touch, not the initial event. Validate by checking ordering against related events. If anomalous ordering is common (>10%), treat as "last modified" and use conservatively.

4. **What happens when the date is NULL or in the future?** Default to the most conservative interpretation — treat as "unknown" or "not yet occurred."

5. **Leakage is relative to the label, not intermediate milestones.** An ordering anomaly vs. an *intermediate* event (e.g., `decision_date` AFTER `payment_date`) is NOT leakage unless it also post-dates the *label* event.

6. **Validate co-occurrence before excluding fields.** Run `SELECT COUNT(*) WHERE field_x IS NOT NULL AND gating_field IS NULL` — if 0, `gating_field` safely bounds `field_x`.

7. **Observation point ≠ journey step.** `target_date` is where the model *observes*; the real-world process has its own timeline. Conflating these causes temporal guard design errors.

8. **Proxy leakage through causal structure.** A temporally safe feature can still leak if it's a near-deterministic proxy for the label (e.g., 99% of onboarding-call attendees buy). Check: does the feature's causal path go *through* the outcome? (Kapoor & Narayanan, 2023)

9. **Preprocessing leakage.** Full-dataset statistics (mean/std normalization, target encoding) before train/test split = invisible leakage. All preprocessing must use training-fold statistics only. (Yang et al., 2022)

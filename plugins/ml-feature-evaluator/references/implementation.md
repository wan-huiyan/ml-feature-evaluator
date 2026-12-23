# Implementation plan and review

Only after a GO from `value-diagnostic.md`.

## Implementation Planning

If the diagnostic says yes, produce an implementation plan covering:

1. **Data source changes** — What tables/columns to add, what joins are needed
2. **Temporal guards** — Exact SQL for date-based gating
3. **Feature encoding** — How raw values map to model features (categorical levels, groupings)
4. **Preprocessing parity** — Every file that needs updating (train, serve, config, data loader)
5. **Display/reporting** — Feature names, data dictionary, client-facing labels. **Full-document audit:** When a new data source is added, grep ALL client-facing documents (PDFs, slides, reports) for every section that references data sources, signal counts, or source lists — not just the section you're editing. Common miss: updating an appendix but leaving the executive summary saying "two data sources" when there are now three.
6. **Testing strategy** — How to validate before deploying (A/B, shadow scoring, offline eval)
7. **Rollback plan** — How to revert if something goes wrong
8. **Monitoring spec** — Post-deployment feature health contract (inspired by Uber's Model Excellence Scores and Google's TFDV):
   - **Expected NULL rate** — what % of NULLs is acceptable in production? Set a threshold and alert above it.
   - **Expected distribution** — define the expected value distribution (e.g., "60% Open, 20% Won, 15% Lost, 5% Paid"). Alert on significant deviations.
   - **Drift threshold** — what level of distribution shift between training and serving triggers investigation? A common choice is PSI (Population Stability Index) > 0.2.
   - **Feature freshness** — does the serving pipeline compute this feature at the same granularity/recency as training? For batch pipelines, this is usually fine; for real-time, stale cache reads can introduce train/serve skew.
   - **Unknown value alerting** — for categoricals, log and alert when unrecognized values appear (new status codes, new tiers). This catches the "client added a code we didn't map" failure mode.

   **Concept drift monitoring** — Track distributional shifts post-deployment using PSI (>0.2 = significant), Wasserstein distance (continuous features), or KS test (p < 0.05, but oversensitive at >50k rows). Tools: Evidently AI for dashboards, alibi-detect for pipeline tests, NannyML CBPE for performance estimation without ground truth labels.

## Critical Review Step

This step is **mandatory** — do not skip it. The review catches blind spots that accumulate during the diagnostic (e.g., missing files in the update checklist, unsafe temporal guards, simpler alternatives). That is why it is a required gate and not an optional one.

### Two-stage review pattern

The review works best when a **fresh agent** with no prior context reads the plan cold. Since skills often run as subagents (which cannot spawn nested subagents), use this two-stage approach:

**Stage 1 (you, the skill):** After producing the implementation plan, append a `REVIEW_REQUEST` block at the end of your response. This signals the caller (top-level agent or user) to spawn the reviewer on your behalf.

Format your output like this:

```
## Implementation Plan
[your plan here]

---
REVIEW_REQUEST: The implementation plan above requires a fresh-perspective review before presenting to the user. Please spawn a review agent with the following prompt:

You are a senior ML engineer reviewing an implementation plan for adding a new data source
to a production ML pipeline. Your job is to find flaws, gaps, and risks.

Review the following implementation plan critically:
[paste the plan above]

Cross-reference against these sources:
- The diagnostic results: [path to diagnostic report]
- The current codebase: [relevant file paths]
- Client documentation: [path to reference docs, if any]

Check for:
1. **Preprocessing parity gaps** — Does the plan update ALL files that need to stay in sync?
2. **Temporal leakage** — Are the proposed date guards actually safe? What edge cases are missed?
3. **Missing rollback plan** — What happens if this breaks production scoring?
4. **Display/label correctness** — Are all proposed display names validated against source documentation? Are ALL sections of client-facing documents consistent (executive summary, data sources, appendices)?
5. **Population edge cases** — What happens for NULL values, missing joins, new codes that appear after deployment?
6. **Testing gaps** — What isn't covered by the proposed testing strategy?
7. **Scope creep** — Is the plan doing more than necessary? Could it be simpler?

Output a structured review with: PASS (no issues), WARN (minor concerns), or BLOCK (must fix before proceeding) for each area.
```

**Stage 2 (the caller):** The top-level agent or user spawns the review agent using the prompt above. The reviewer reads the plan cold and produces a structured critique. The caller then either:
- Sends the review findings back to the skill for plan revision, or
- Presents both the plan and review to the user for their judgment.

**Why two stages?** Subagents cannot spawn nested subagents. The old approach (skill tries to spawn reviewer directly) silently fell back to self-review, defeating the purpose. The two-stage pattern ensures a genuinely fresh perspective every time by delegating the spawn to the caller, which always has Agent tool access.

**If you ARE running as a top-level agent** (not a subagent) and can confirm you have Agent tool access, you may spawn the reviewer directly instead of outputting REVIEW_REQUEST. But default to the two-stage pattern — it works in all contexts.

## Implementation Plan Review — Common Bugs Checklist

Watch for these patterns while writing the plan. Each is a silent-breakage risk that reviewers should verify.

| Bug | Rule | Why It Matters |
|-----|------|---------------|
| **Backward-compat category name mismatch** | Fallback/`else` branch must emit the **old** category strings the existing model was trained on, not the new names | XGBoost silently produces wrong predictions on unseen categories |
| **Schema vs SELECT drift** | Only declare columns in the output schema that appear in the final SELECT | Dataform/dbt enforce alignment — intermediate CTE columns in the schema fail at compile time |
| **Dead code from temporal gating** | When temporal guards NULL out most records' status codes, the fallback path becomes the primary classification path — design it accordingly | Tests written against explicit code sets miss that 99% of records flow through the fallback |
| **Snapshot tables lack history** | Snapshot tables show terminal state only; check for versioned history sources (SCD, CDC, changelogs) that provide exact point-in-time state. Test ALL ID-like columns for join overlap — don't conclude "no bridge" from one column. | Affects populations where entities transition through states; versioned sources eliminate the gap entirely |
| **Explicit sets vs prefix matching** | Use explicit code sets but add monitoring for unrecognized values: `logger.warning(f"Unknown codes: {observed - known}")` | Explicit sets are safe today but silently misclassify future codes the client adds |
| **Fallback sentinel conflation** | Check `df['status_code'].isna()` instead of `df[stage_col] == 'No Record'` | Sentinel values conflate "genuinely missing" with "temporally gated away" — fragile if defaults change |
| **Category ordering** | Order categories least-to-most positive: No Record → Lost → Open → Won → Paid | Non-monotonic ordinal encoding confuses humans and can affect linear model components |
| **Re-export noise in versioned history** | Filter consecutive rows with identical state using `LAG()` when computing transition-based features | SCD/CDC tables often contain system re-exports that inflate transition counts |

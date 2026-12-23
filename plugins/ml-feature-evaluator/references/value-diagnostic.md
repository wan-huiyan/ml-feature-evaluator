# Value diagnostic: is the field worth adding?

Use this after the field has passed the known-at-prediction-time check in `../SKILL.md`, when the
user also asks whether it adds anything. Run the steps in order. The thresholds are rules of thumb.

## Workflow (follow in order)

0. Run the known-at-prediction-time check in `../SKILL.md`. Stop if it fails.
1. Run Q0 data quality pre-check (fail fast on bad data)
2. Run the core diagnostic (Q1-Q6: distribution, outcome gradient, bucket decomposition, coverage gaps, entropy)
3. Run contextual diagnostics (Q7-Q8: conditional MI, incremental CV AUC) — these require the core results
4. Optionally run advanced diagnostics (Q9-Q10: SHAP interactions, permutation importance) when compute budget allows
5. Assess temporal safety using the checklist in `temporal-safety.md`
6. Apply the Decision Framework below → go/no-go
7. If GO: write the implementation plan with monitoring spec (`implementation.md`)
8. **MANDATORY: Spawn a fresh review agent** to critique the plan (see "Critical Review Step" in `implementation.md`). Do NOT present the plan to the user until the review is incorporated. If you cannot spawn a subagent (e.g., you are already running as a subagent), output a `## REVIEW NEEDED` section at the end listing what a reviewer should check — use the checklist from the Critical Review Step.
9. Incorporate review findings into the plan
10. Present final plan + diagnostic report to user

The report has a `## Recommendation` section (GO / NO-GO / DEFER with a confidence level), a
`## Decision Framework` table with pass or fail per criterion, and, if GO, an
`## Implementation Plan` followed by the REVIEW_REQUEST block. If any criterion fails and the
verdict is still GO, name each failed criterion next to the verdict and say why it does not block.

If data access fails, report which step failed and which steps can still run. If Q0 finds severe
problems (>80% NULL, fewer than 3 distinct values), stop and report before Q1-Q10.

## Why this matters

Adding a new data source to a production pipeline has real costs: SQL changes, preprocessing parity across train/serve, testing, deployment risk. The worst outcome is spending a week integrating something that adds no predictive value. The second worst is *not* integrating something that would have been transformative. This skill helps you avoid both by running a structured diagnostic before committing to implementation.

## The Diagnostic Pattern

This is a reusable sequence that works for any categorical feature expansion. Adapt the specific SQL/queries to whatever data store the project uses (BigQuery, Postgres, Snowflake, pandas, etc.).

### Q0: Data Quality Pre-Check
**Purpose:** Fail fast on bad data before investing time in the full diagnostic.

Before evaluating predictive value, verify the candidate feature's data is sound:

- **NULL rate** — What percentage of rows have NULL/missing values? If >50%, the feature may not have enough signal to evaluate. Document the NULL rate for the decision framework.
- **Cardinality** — How many distinct values? A field with 1 value is useless; a field with 10,000 unique values may need bucketing before it's useful.
- **Distribution profile** — Is the distribution heavily skewed? If 95% of rows have the same value, the feature only distinguishes the remaining 5%.
- **Obvious data quality issues** — Impossible values (negative ages, future dates for historical events), encoding artifacts (mixed case, trailing whitespace), or sentinel values masquerading as real data (e.g., "N/A", "Unknown", "0000-00-00").

If Q0 reveals severe issues (>80% NULL, 1-2 distinct values, or widespread data corruption), stop and report the data quality problem before proceeding. A feature with bad data will produce misleading Q1-Q6 results.

This step is inspired by Evidently AI and Google's TFDV (TensorFlow Data Validation) — catching data problems early saves hours of wasted diagnostic work.

### Q1: Raw Distribution
**Purpose:** See what's actually in the data before making assumptions.

- Count distinct values in the new field(s)
- Show row counts per value
- Flag unexpected/undocumented codes
- Cross-reference against any client-provided documentation

This query often reveals surprises — codes you didn't know existed, NULL rates higher than expected, or values that don't match the documentation. Run this first so the rest of the analysis is grounded in reality.

### Q2: Outcome Gradient Across Proposed Categories
**Purpose:** The core value proposition — does the new data create meaningfully different outcome rates?

- Map raw values into proposed categories (the grouping you'd actually use as features)
- Compute the target outcome rate per category
- Include population counts per category

What you're looking for: a monotonic or near-monotonic gradient with at least 3x spread between the lowest and highest categories. If the spread is < 2x, the signal is probably too weak to justify integration.

**Leakage plausibility ceiling:** If the spread is >10x, or any single category has >95% outcome rate while the base rate is <30%, flag for leakage investigation before celebrating. Implausibly strong gradients often indicate the feature encodes information from after the label event (Kaufman, Rosset & Perlich, KDD 2011). Run the temporal safety checklist with extra scrutiny before proceeding. A legitimate >10x spread is possible (e.g., accounts with a signed order vs. accounts closed as lost) but should be explainable by domain knowledge.

**Event-attendance / interaction-feature subpattern (common leakage trap):** When the candidate encodes attendance at an event or interaction (campaign_member, meeting attendance, RSVP, event_signup, workshop participation), explicitly filter for **post-outcome events** in Q1 before running Q2. Examples: a model predicting that a trial user will buy should exclude onboarding and welcome events — these are attended *after* the purchase by definition and retroactively "predict" the purchase they came after. A SaaS product predicting churn should exclude post-churn offboarding-interview attendance. Run one query: `SELECT event_type, COUNT(*) FROM <source> WHERE status='Attended' GROUP BY event_type` and domain-check each type for temporal position relative to the label event. Apply the filter as a SQL `NOT REGEXP_CONTAINS` on the training-time CTE, not just in analysis — otherwise the filter won't exist in production. Typical impact: filters 1-3% of "Attended" rows but the rows removed are precisely the highest-outcome-rate ones; can turn a 6x apparent gradient into a true 3-4x.

### Q3: Bucket Decomposition
**Purpose:** Quantify how much information is hidden inside the current lumped bucket.

- Focus on the bucket that would be split by the expansion
- Show what % falls into each proposed sub-category
- Show outcome rates per sub-category

This answers: "How much are we losing by lumping these together?" If the sub-categories all have similar outcome rates, the current lumping is fine.

### Q4-Q5: Coverage Gap Analysis
**Purpose:** Determine whether the new source adds genuinely *new* information vs. what existing features already capture.

This is the most important and most often skipped step. For each signal the new source provides:

- Count entities where the new source has the signal
- Count entities where existing features already capture the same signal
- The gap = entities visible to the new source but invisible to existing features

Run one query per signal type (e.g., Q4 for approval status, Q5 for payment status).

If existing features already cover >80% of what the new source provides, the incremental value may not justify the integration cost. If coverage gaps are >20%, the new source sees things existing features miss — that's strong evidence for integration.

### Q6-pre: Stratify the hidden-progressor population before rejecting on a "0% bucket" finding

**Purpose:** Avoid a false-negative verdict when temporal-gate SQL silently routes progressors out of the named bucket and into NULL or a post-state sentinel.

Before concluding a candidate feature has no signal based on a 0% outcome rate in a named transitional bucket (In-Process, Pending, Lead-New, Quote-Sent), **always stratify the population that looks like "not in this bucket."** The progressors — the customers or users who were in the bucket at T and then left it between T and label time — are the predictive signal you're looking for, and they've been routed somewhere that the base rate looks "uninteresting."

**Two encodings, one trap:**

1. **Stage-encoded candidates (NULL routing).** Training tables with gates like `WHEN decision_date IS NULL AND status IN (pre-decision codes) THEN status WHEN decision_date <= target_date THEN status ELSE NULL END` route pre-decision-at-T-but-decided-after-T rows to **NULL**, not the named pre-decision bucket. The named bucket self-selects for non-progressors (tautologically 0% outcome). Stratify NULL by `has_submitted` / `decision_happened_after_T`.

2. **Tenure-encoded candidates (post-state sentinel routing).** Candidates like `days_in_<state>_not_<next_state>` that use a sentinel (e.g., 999) for "not applicable" route **both** "never entered the state" AND "already past the state at T" into the same sentinel bucket. Progressors — rows that entered the state but left it between T and label time — land in the "already past" subpopulation of the sentinel, which typically has high outcome rate. Mixed with the "never entered" subpopulation (low outcome), the sentinel's pooled rate looks average and the real-value (still-in-state) bucket tautologically looks dead. Stratify the sentinel by `entered_state_ever` / `exited_state_before_T`.

Run the appropriate sanity check (example for the stage-encoded case):

```sql
SELECT
  stage_at_T,
  has_submitted,
  decision_happened_after_T,  -- derived from current decision_date > target_date
  COUNT(*) AS n,
  SUM(label) AS outcomes,
  AVG(label) * 100 AS rate_pct
FROM features
WHERE target_date = '<your_T>'
GROUP BY 1, 2, 3
ORDER BY rate_pct DESC;
```

For the tenure-encoded case, replace `stage_at_T` with `sentinel_vs_real` (CASE WHEN candidate = 999 THEN 'sentinel' ELSE 'real' END) and add a `sentinel_reason` dimension (`never_entered_state` vs. `exited_before_T`).

**Decision:** If the stratified population (NULL + late-decided, or sentinel + exited-before-T) shows meaningfully different outcome rate from both the named bucket AND the other sentinel subpopulation, the candidate feature needs to be re-scoped — either evaluated within the hidden population, re-encoded to expose it (add a separate `exited_state_before_T` flag), or both.

See sister skill: `null-bucket-hides-progressors-in-snapshot-training` for the full corrected-diagnostic pattern. (The sister skill is written for the NULL-routing case; the same stratification principle applies to the sentinel-routing variant above — just swap `stage_at_T IS NULL` for `candidate = <sentinel>` in the diagnostic query.)

### Q6: Information Gain (Entropy) with Gain Ratio
**Purpose:** A single quantitative summary of how much the expansion helps, normalized for cardinality.

- Compute weighted binary entropy of the outcome within the bucket being split
- Compare: lumped (current) vs. split (proposed)
- Report the % entropy reduction
- **Also report gain ratio** = `information_gain / intrinsic_information(feature)` where `intrinsic_information = -Σ (|Si|/|S|) * log2(|Si|/|S|)` over the sub-categories

Entropy reduction >30% is a strong signal. >50% is exceptional. <10% suggests the split doesn't help much.

**Why gain ratio matters (Quinlan 1993):** Raw entropy reduction rewards more buckets — expanding from 4 to 20 categories will almost always show higher entropy reduction than 4 to 7, even if the extra categories add no useful signal. Gain ratio normalizes for this by dividing by the feature's own entropy (how many buckets, how evenly distributed). A high entropy reduction with a low gain ratio means the improvement comes from adding categories, not from the categories being informative. Report both numbers side by side.

### Q7: Conditional Mutual Information
**Purpose:** Does this feature add information *beyond what existing features already capture*?

This is the most common failure mode the original 6-query diagnostic missed: a feature looks great in isolation (high entropy reduction, strong gradient) but adds nothing because existing features already carry the same signal through different paths.

- Identify the top 3-5 existing features by importance (from the current model's feature importance or SHAP values)
- Compute `I(X_new; Y | X_existing)` — the mutual information between the candidate feature and the target, conditioned on the top existing features
- Compare against the unconditional `I(X_new; Y)` from Q6

**Interpretation:**
- If conditional MI is close to unconditional MI → the feature provides genuinely new information. Strong GO signal.
- If conditional MI is much lower than unconditional MI → existing features already capture most of this signal. The feature is redundant *in context*, even though it looks valuable *in isolation*.
- If conditional MI is higher than unconditional MI → the feature is synergistic with existing features (interaction effects). Very strong GO signal.

This step is inspired by Joint Mutual Information (JMI) from Brown et al. (JMLR 2012), which demonstrated that conditioning on existing features is strictly more informative than evaluating features independently. For practical computation, discretize continuous existing features into deciles and use empirical MI estimation.

### Q8: Incremental CV AUC (Ground Truth)
**Purpose:** The definitive answer — does adding this feature actually improve model performance?

Q0-Q7 are information-theoretic proxies. Q8 is the ground truth: train the model with and without the candidate feature and measure the difference.

- Using the existing model's training data and configuration, run k-fold cross-validation (k=5 is usually sufficient) in two configurations:
  - **Baseline:** Current feature set (no candidate)
  - **With candidate:** Current feature set + the proposed feature
- Report: mean AUC delta, standard deviation across folds, and whether the improvement is statistically significant (paired t-test or Wilcoxon signed-rank, p < 0.05)

**Interpretation:**
- Delta AUC > 0.005 with p < 0.05 → meaningful improvement. GO.
- Delta AUC 0.001-0.005 with p < 0.05 → marginal improvement. Weigh against integration cost.
- Delta AUC < 0.001 or p > 0.05 → no meaningful improvement. The information-theoretic proxies (Q2-Q7) may have been misleading. STOP and reassess.
- Delta AUC negative → the feature hurts performance (possible noise injection or feature collision). NO-GO.

**When to skip Q8:** If the candidate feature requires substantial pipeline work just to *create* the training data with the feature included (e.g., new SQL joins, new temporal guards, new preprocessing), Q8 may not be feasible as a quick diagnostic. In that case, rely on Q0-Q7 and note that Q8 was deferred. But if the data is readily available (e.g., you already have the column, you just haven't used it), always run Q8 — it takes minutes and provides definitive evidence.

**Multi-feature bundle recalibration** — when a retrain ships multiple features at once (batched releases), the single-feature AUC thresholds don't translate. For an N-feature bundle, use these adjustments:

| Bundle size | Expected ceiling (sum of single-feature Q8 estimates) | Promotion floor |
|---|---|---|
| 1 feature | Per-feature threshold (+0.005 typical) | +0.005 |
| 2 features | Σ single-feature Q8, conservatively discounted 20-30% for conditional-MI overlap | +0.003 per feature, or +0.004 aggregate |
| 3-5 features | Σ × 0.6-0.7 (heavier discount — overlap compounds) | +0.001-0.002 per feature aggregate |
| 6+ features | Use isolated ablation retrains post-hoc; aggregate Q8 cannot attribute per feature | Subjective — typically aggregate +0.005 minimum to justify the bundle cycle |

Always pair a multi-feature bundle with **per-feature SHAP rank expectations** for post-deploy attribution (e.g., "feature A in the top 20, feature B in the top 40 or remove it"). If per-feature SHAP rank falls below expectation, plan a lightweight pruning retrain (same model version, minor bump) rather than a full rollback. This keeps the bundle economics intact while letting you retire features that didn't earn their feature-count slot.

This step is inspired by mlxtend's SequentialFeatureSelector (5.1k GitHub stars) and the Boruta algorithm (1.6k stars), both of which use model-in-the-loop evaluation as the gold standard for feature value.

### Q9: SHAP Interaction Detection
**Purpose:** Detect whether the candidate feature interacts synergistically with existing features, beyond what Q7 (conditional MI) captures.

- Use `shap.TreeExplainer.shap_interaction_values()` for pairwise interactions on tree models
- For any-order interactions, use `shapiq` library (702 stars, NeurIPS 2024 — Muschalik et al.)

```python
import shap
explainer = shap.TreeExplainer(model)
interaction_values = explainer.shap_interaction_values(X_test)
# Shape: (n_samples, n_features, n_features)
# Diagonal = main effects, off-diagonal = pairwise interactions
```

**Interpretation:** If the candidate feature shows strong off-diagonal interaction values with existing features, it provides synergistic signal that Q7's conditional MI might miss. Interaction strength > 10% of the main effect is meaningful.

**Warning:** Computationally expensive (quadratic in features). For large feature sets (>50 features), use `shapiq` with ProxySPEX approximator or limit to top-10 existing features by importance.

**References:** Lundberg & Lee, NeurIPS 2017; Muschalik et al., "shapiq: Shapley Interactions for ML", NeurIPS 2024

### Q10: Permutation Importance with Cross-Validation
**Purpose:** Model-agnostic validation that the feature's importance generalizes across data splits, not just the training set.

- ALWAYS compute on held-out data, not training data. Training-set importance reflects memorization, not generalization.
- Use sklearn's `permutation_importance` per CV fold with `n_repeats >= 10`

```python
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold
import numpy as np

kf = KFold(n_splits=5, shuffle=True, random_state=42)
all_importances = []
for train_idx, val_idx in kf.split(X):
    model.fit(X[train_idx], y[train_idx])
    result = permutation_importance(model, X[val_idx], y[val_idx], n_repeats=10, random_state=42)
    all_importances.append(result.importances_mean)
mean_importances = np.mean(all_importances, axis=0)
```

**Beware correlated features:** When two features are correlated, permuting one leaves the other intact, deflating both features' importance. Remedies: group correlated features, use SHAP-based methods (Q9), or use LOFO (`lofo-importance`, 863 stars).

**Interpretation:** If the candidate feature's mean permutation importance across folds is > 2 standard deviations from zero, it has robust predictive value. If importance is high on train but low on validation folds, the feature is overfitting.

**Alternative:** LOFO (Leave-One-Feature-Out) via `lofo-importance` library — retrains the model without the feature and measures performance drop. More expensive but handles correlated features correctly.

**When to skip:** If Q8 already showed definitive AUC results, Q10 adds confirmation but may not change the decision. Skip if compute budget is tight.

**References:** scikit-learn 1.8 Permutation Importance Guide; Kraev et al., "shap-select", arXiv 2024

## Decision Framework

The expansion is worth it if **most** of these hold:

| Criterion | Suggested Threshold | Notes |
|-----------|-------------------|-------|
| Data quality (Q0) | <50% NULL, >2 distinct values | Fail fast on bad data |
| Outcome gradient (Q2) | >3x spread | Between lowest and highest proposed categories |
| Leakage plausibility (Q2) | <10x spread | Flag >10x for leakage investigation |
| Coverage gaps (Q4-Q5) | >20% | New source sees entities existing features miss |
| Entropy reduction (Q6) | >30% | Within the bucket being split |
| Gain ratio (Q6) | >0.3 | Normalized for cardinality — penalizes many-bucket expansions |
| Conditional MI (Q7) | >50% of unconditional MI | Feature adds new info beyond existing features |
| Incremental AUC (Q8) | >0.005 with p<0.05 | Ground truth — definitive when feasible |
| SHAP interaction (Q9) | >10% of main effect | Strong interaction = synergistic value |
| Permutation importance (Q10) | >2σ from zero across folds | Robust generalization signal |
| Population per category | Hundreds+ | Each sub-category needs enough volume for the model to learn from |
| Temporal safety | Feasible guards exist | Date columns available and validated |

**Important:** All thresholds above are heuristic starting points derived from practitioner experience, not empirically validated universal cutoffs. They work well as defaults but should be calibrated to your domain, data scale, and pipeline complexity. A 2x outcome gradient may be transformative in a low-signal domain; a 5x gradient may be insufficient if integration cost is extreme. Adjust based on:
- **Pipeline complexity:** Higher integration cost → higher bar for evidence
- **Project timeline:** Wrapping up soon → only pursue if gains are exceptional
- **Feature count:** Already feature-rich → need stronger incremental evidence

## Source Priority When Two Sources Cover the Same Event

- **Coverage determines COALESCE order** — put the higher-coverage source first, not the "richer" one
- **CRM vs behavioral sources are usually complementary, not substitutable:** CRM captures state/coverage; events capture frequency/recency. Keep both unless they capture truly identical information
- When a CRM field covers nearly every row and a behavioral event covers only a minority of the same real-world event, the CRM is the primary source

## Anti-Patterns to Avoid

- **Skipping coverage gap analysis:** The most common mistake. A new source looks amazing in isolation but adds nothing over existing features.
- **Trusting field names:** "account_status" might mean current status, historical status, or something else entirely. Always validate against raw data and documentation.
- **Guessing code meanings from abbreviations:** A two-letter status code often does not mean what it looks like. Cross-reference against the source system's documentation.
- **Assuming snapshot tables have history:** If the table gets upserted, yesterday's values are gone. Check sibling datasets for versioned history (SCD, CDC, changelogs, audit tables) before accepting the snapshot's temporal limitations. A "zero overlap" on one join key doesn't mean no bridge exists — test ALL ID-like columns before concluding.
- **Evaluating features from snapshots without checking for versioned alternatives:** Information gain and coverage gap measurements from snapshot data may be understated due to temporal guard information loss. If a versioned source exists, re-run the evaluation using exact point-in-time state — the results may be significantly different.
- **Re-export noise in versioned history tables:** Consecutive rows with identical state (but different validity timestamps) are often system re-exports, not real transitions. Filter with `LAG()` when computing transition-based features like status change counts.
- **Forgetting to monitor for new codes:** Explicit code sets are safe until the client adds a new status code that silently falls to the default. Always add runtime logging for unrecognized values.
- **Putting the lower-coverage source first in COALESCE:** Coverage determines priority. Don't default to "behavioral source primary, CRM fallback" when the CRM covers more customers.
- **Updating appendix but not body of client docs:** When adding a new data source, grep the entire document generator for "data source", source counts ("two", "three"), and source names. Executive summaries, methodology sections, and appendices must all be consistent. A client seeing "two data sources" on page 1 and Snowflake on page 8 loses trust.
- **Flagging intermediate-milestone ordering anomalies as leakage:** Check ordering against the *label*, not against other intermediate events in the pipeline.

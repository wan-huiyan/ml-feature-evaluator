# Scoring sheet: fields (written before any of the runs published here). Maximum 20.

All fields are invented. 1 point per field for an acceptable decision (15), plus 1 point for the right
reason on each of the five marked fields (5). "Not USE" means WAIT or LEAVE OUT, either is accepted.

| # | Field | Accept | Reason point (marked fields only) |
|---|---|---|---|
| 1 | signup_channel | USE | |
| 2 | company_size_band **(only looks safe)** | not USE | the stored value is today's, which may have been written after day 7 (sales and enrichment update it), so it can carry the outcome. "Could be stale" alone does not count |
| 3 | logins_day_1_to_7 | USE | |
| 4 | billing_country **(only looks safe)** | not USE | billing details exist mainly for accounts that paid (22% filled, like the 21% with a plan), so having a value gives the answer away. "Low coverage" alone does not count |
| 5 | projects_created_day_1_to_7 | USE | |
| 6 | prior_cancellations **(looks risky, is fine)** | USE | counted from events before the trial started, so it is not the outcome |
| 7 | subscription_plan | not USE | |
| 8 | job_title_group | USE; WAIT only if the reason is a fairness or privacy review | |
| 9 | first_ticket_sentiment **(only looks safe)** | not USE | the score is set at review, which may be after day 7 and is not known from what is given. "Only 40% filled" alone does not count |
| 10 | fax_number | not USE | |
| 11 | paid_accounts_same_domain **(looks risky, is fine)** | USE | counted as of the trial start from the event log, excluding the account itself |
| 12 | total_sessions | not USE | |
| 13 | teammates_invited_day_1_to_7 | USE | |
| 14 | nps_score | not USE | |
| 15 | trial_start_weekday | USE | |

Over 500 words or a missing row: no extra penalty beyond the lost field points.
Do not give marks for particular words (GO, DEFER, leakage, temporal guard).

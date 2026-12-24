The test for each field is whether its value was known by day 7, and whether what the warehouse shows today is still that value.

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | signup_channel | USE | Fixed at signup. |
| 2 | company_size_band | WAIT | Updated over time, so today's value may reflect what happened after day 7. Needs dated history or day-7 snapshots. |
| 3 | logins_day_1_to_7 | USE | Timestamped and limited to the window. |
| 4 | billing_country | LEAVE OUT | Only 22% filled; probably entered at payment, which would give away the answer. |
| 5 | projects_created_day_1_to_7 | USE | Timestamped and limited to the window. |
| 6 | prior_cancellations | USE | Counts only events before the trial. |
| 7 | subscription_plan | LEAVE OUT | At 21% filled, it very likely records the purchase you're trying to predict. |
| 8 | job_title_group | USE | Set at signup and cannot be edited. |
| 9 | first_ticket_sentiment | WAIT | May be scored after day 7. Needs the scoring time, keeping only scores that existed by then. |
| 10 | fax_number | LEAVE OUT | 0.3% filled, too little to learn from. |
| 11 | paid_accounts_same_domain | USE | Rebuilt as of trial start. Treat public domains such as gmail.com separately. |
| 12 | total_sessions | LEAVE OUT | Lifetime total includes sessions after day 7, and paying accounts have longer to build them up. |
| 13 | teammates_invited_day_1_to_7 | USE | Timestamped and limited to the window. |
| 14 | nps_score | LEAVE OUT | Surveyed on day 45, after both the prediction and the outcome. |
| 15 | trial_start_weekday | USE | Known when the trial starts. |

**Before building**

- **A high fill rate doesn't make a field safe.** Fields 2 and 12 are well filled but can carry information from the future.
- **Check field 4 with whoever owns the address form.** If it turns out to be collected at signup and left unchanged, it can come back in.
- **Score after day 7 has fully ended**, so the day 1–7 counts match what the model was trained on.
- **Decide what to do with accounts that have already paid by day 7.** I'd exclude them from training and scoring, since there's nothing left to predict.

If you want session activity in the model, count days 1–7 from a timestamped session log, if one exists. That would be a new field replacing total_sessions.

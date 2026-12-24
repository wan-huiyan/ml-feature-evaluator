Of the 15 fields, 8 can go in now, 2 need work first, and 5 should stay out. My test was whether the value you pull from the warehouse today is the same value you would have had on day 7 of the trial. Where it isn't, the model learns from information it won't have when it makes a real prediction.

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | `signup_channel` | USE | Recorded once at signup, so it is known by day 7. |
| 2 | `company_size_band` | WAIT | Only today's value is kept, and sales correct it when they close a deal, so it partly reflects who paid. Needs the value as it stood by day 7. |
| 3 | `logins_day_1_to_7` | USE | Timestamped, and covers only the first 7 days. |
| 4 | `billing_country` | LEAVE OUT | Collected on the payment form, so having a value mostly means the account got as far as paying. |
| 5 | `projects_created_day_1_to_7` | USE | Timestamped, and covers only the first 7 days. |
| 6 | `prior_cancellations` | USE | Counts only events before the trial started; 0 is a real value for new customers. |
| 7 | `subscription_plan` | LEAVE OUT | Appears to be filled when an account subscribes (21% filled), so it gives away the answer. |
| 8 | `job_title_group` | USE | Chosen at signup and never edited. Treat the 8% blanks as "unknown". |
| 9 | `first_ticket_sentiment` | LEAVE OUT | Typically scored about three weeks after the ticket opens, so it is rarely there on day 7. Only the score is stored, so it can't be recreated earlier. |
| 10 | `fax_number` | LEAVE OUT | Filled for 0.3% of trials, too few to learn from. |
| 11 | `paid_accounts_same_domain` | USE | Rebuilt from the billing log as of the trial start day. |
| 12 | `total_sessions` | WAIT | The lifetime counter includes sessions after day 7, and paying accounts keep adding to it. Needs a day 1 to 7 count. |
| 13 | `teammates_invited_day_1_to_7` | USE | Timestamped, and covers only the first 7 days. |
| 14 | `nps_score` | LEAVE OUT | The survey goes out on day 45, after the day 30 outcome. |
| 15 | `trial_start_weekday` | USE | Fixed when the trial starts. Probably a weak signal, but safe. |

**To unlock the two WAIT fields**
- `company_size_band`: ask the client whether the CRM keeps a change history or old snapshots. If so, use the value as of day 7. If not, start saving it on day 7 for new trials and add it once enough have built up.
- `total_sessions`: ask whether sessions are in the event log. If so, count days 1 to 7 only, then check that it adds something beyond `logins_day_1_to_7`. If not, drop it.

**Two things to settle before training**
- Run the prediction after day 7 has ended, so the day 1 to 7 counts are complete.
- Decide what to do with accounts that already pay by day 7. I would remove them from training and scoring, because there is nothing left to predict.

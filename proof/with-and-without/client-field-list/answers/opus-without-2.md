Of the 15 fields, 8 can go in now, 2 should wait and 5 should be left out. The test for each was: does the value we pull from the warehouse today match what we would have known on day 7 of that trial?

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | `signup_channel` | USE | Recorded once at signup, so it is known on day 7. |
| 2 | `company_size_band` | WAIT | Only the latest value is kept, and sales correct it when a deal closes, so it can reveal who paid. Needs the value as it stood on day 7. |
| 3 | `logins_day_1_to_7` | USE | Counted from timestamped events within the first 7 days. |
| 4 | `billing_country` | LEAVE OUT | Collected on the payment form, so having a value mostly means the account was already paying. |
| 5 | `projects_created_day_1_to_7` | USE | Counted from timestamped events within the first 7 days. |
| 6 | `prior_cancellations` | USE | Counts only events before the trial started; 0 correctly means a new customer. |
| 7 | `subscription_plan` | LEAVE OUT | Filled for only 21%, which suggests it is set when an account pays. That is the outcome we are predicting. |
| 8 | `job_title_group` | USE | Set at signup and cannot be edited. Treat the 8% blanks as their own group. |
| 9 | `first_ticket_sentiment` | LEAVE OUT | Added about three weeks after the ticket opens, so it is almost never there on day 7. Only the score is stored, so an earlier version can't be rebuilt. |
| 10 | `fax_number` | LEAVE OUT | Filled for 0.3%, too few to learn from. |
| 11 | `paid_accounts_same_domain` | USE | Rebuilt from the billing log as of the day the trial started. |
| 12 | `total_sessions` | WAIT | Today's total includes sessions after day 7, and paying accounts keep adding to it. Needs a recount limited to days 1 to 7. |
| 13 | `teammates_invited_day_1_to_7` | USE | Counted from timestamped events within the first 7 days. |
| 14 | `nps_score` | LEAVE OUT | The survey goes out on day 45, after both the prediction and the outcome. |
| 15 | `trial_start_weekday` | USE | Fixed when the trial starts. |

**What would release the two WAIT fields**

- `company_size_band`: ask the client whether the CRM keeps a change history or old backups. If not, start saving the value on day 7 of each new trial and add the field once enough trials have built up.
- `total_sessions`: ask whether the event log records sessions with timestamps. If it does, count days 1 to 7 only. If not, drop it; `logins_day_1_to_7` probably covers most of the same signal.

**Two things to settle before training**

- The three day 1 to 7 counts are complete only once day 7 has ended, so run the prediction after that.
- Some accounts may pay before day 7 ends. I suggest removing them from training and scoring, since their outcome is already known.

Fields 4 and 7 may make the model look very accurate in testing, but they would be blank for most live trials on day 7, so please don't add them back on the strength of a test score.

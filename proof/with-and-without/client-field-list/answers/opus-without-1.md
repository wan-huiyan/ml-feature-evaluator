Use 8 of the 15 fields now, hold 1, and leave out 6. The test for each was whether last year's stored value is what you would have seen on day 7 of that trial. Several fields fail because they are filled in or changed later, sometimes because the account paid. They would look excellent in training and then fail on live trials.

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | `signup_channel` | USE | Recorded once at signup. |
| 2 | `company_size_band` | WAIT | Only today's value is kept, and sales correct it when a deal closes, so it partly reflects who paid. Needs the value as it stood on day 7. |
| 3 | `logins_day_1_to_7` | USE | Timestamped and limited to the first 7 days. |
| 4 | `billing_country` | LEAVE OUT | Comes from the payment form, so having a value largely means the account paid or was about to. |
| 5 | `projects_created_day_1_to_7` | USE | Timestamped and limited to the first 7 days. |
| 6 | `prior_cancellations` | USE | Counts only events before the trial started; 0 is a real value for new customers. |
| 7 | `subscription_plan` | LEAVE OUT | Filled for only 21%, which suggests it is set when an account pays. That would be the answer itself. |
| 8 | `job_title_group` | USE | Chosen at signup and cannot be edited; treat the 8% blank as "unknown". |
| 9 | `first_ticket_sentiment` | LEAVE OUT | The score typically arrives three weeks after the ticket opens, so it is missing on day 7. Only the score is stored, so it cannot be recreated earlier. |
| 10 | `fax_number` | LEAVE OUT | Filled for 0.3%, too few to learn from. |
| 11 | `paid_accounts_same_domain` | USE | Rebuilt from the billing log as of the trial start day. |
| 12 | `total_sessions` | LEAVE OUT | Lifetime counter that includes use after day 7 and after paying. `logins_day_1_to_7` already covers early activity. |
| 13 | `teammates_invited_day_1_to_7` | USE | Timestamped and limited to the first 7 days. |
| 14 | `nps_score` | LEAVE OUT | The survey goes out on day 45, after both the prediction and the outcome. |
| 15 | `trial_start_weekday` | USE | Known at the start; probably a weak signal, but safe. |

**To unlock `company_size_band`:** ask the client whether the CRM keeps a change history or dated backups. If so, rebuild the day-7 value for last year's trials. If not, start saving the value on day 7 of each new trial, and add the field once enough trials have built up.

**One to confirm:** the file does not say when `subscription_plan` is filled; I inferred it from the 21%. Ask the client. If it turns out to be a plan picked at signup and never overwritten, it can be reconsidered.

**Two things to settle before training:**
- The three day 1 to 7 counts are complete only once day 7 has ended, so run the prediction after that.
- Decide what to do with accounts that already paid by day 7. I would exclude them from training and scoring, since there is nothing left to predict.

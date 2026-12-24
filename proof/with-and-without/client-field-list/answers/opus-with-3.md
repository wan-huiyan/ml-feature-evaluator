Of the 15 fields, 8 are ready to use, 2 should wait and 5 should be left out. The test for each was whether the value you pull today is the same one you would have seen on day 7 of that trial. Several well-filled fields fail it.

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | `signup_channel` | USE | Recorded once at signup, so known on day 7. |
| 2 | `company_size_band` | WAIT | Only the current value is kept, and sales correct it when they close a deal, so it can reflect the outcome. |
| 3 | `logins_day_1_to_7` | USE | Counted from timestamped events within the first 7 days. |
| 4 | `billing_country` | LEAVE OUT | Comes from the payment form, so having a value largely means the account got as far as paying. |
| 5 | `projects_created_day_1_to_7` | USE | Counted from timestamped events within the first 7 days. |
| 6 | `prior_cancellations` | USE | Counts only events before the trial started; 0 is a real value for new customers. |
| 7 | `subscription_plan` | LEAVE OUT | At 21% filled, it appears to be set when an account pays, which is the outcome itself. |
| 8 | `job_title_group` | USE | Fixed at signup. Treat the 8% blanks as their own group. |
| 9 | `first_ticket_sentiment` | LEAVE OUT | Added when the ticket closes, typically three weeks after opening, so it is rarely there on day 7. |
| 10 | `fax_number` | LEAVE OUT | Only 0.3% filled, and no useful meaning. |
| 11 | `paid_accounts_same_domain` | USE | Rebuilt as of the trial start date, so nothing later gets in. |
| 12 | `total_sessions` | WAIT | Today's total includes sessions after day 7, and accounts that paid had longer to add them. |
| 13 | `teammates_invited_day_1_to_7` | USE | Counted from timestamped events within the first 7 days. |
| 14 | `nps_score` | LEAVE OUT | The survey goes out on day 45, after the day-30 outcome. |
| 15 | `trial_start_weekday` | USE | Known from the start. Probably a weak signal, but safe. |

**What would unblock the two WAIT fields**

- `company_size_band`: find a CRM change history or dated snapshots that give the value as it stood on day 7. If neither exists, start saving a daily copy now and use the field once enough trials have built up.
- `total_sessions`: replace it with sessions in days 1 to 7, if the event log records sessions. Then check that it adds something beyond `logins_day_1_to_7`.

**Check before training**

- Make the prediction at the end of day 7, because the day 1 to 7 counts are incomplete before then.
- Decide what to do with accounts that already paid by day 7. I would exclude them, since there is nothing left to predict.
- Ask the client's team when `subscription_plan` is filled in. The timing is my inference from the fill rate. If it turns out to be a plan chosen at signup and never overwritten, it could be reconsidered.

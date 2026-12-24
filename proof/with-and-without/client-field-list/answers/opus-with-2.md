Use 8 of the 15 fields now, hold 3 until they are fixed, and leave 4 out. The test for each was whether the value we pull today is the value we would have had on day 7 of the trial. Several well-filled fields fail it because they are updated later, or exist only once someone pays. I worked from the field descriptions and have not queried the warehouse.

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | `signup_channel` | USE | Recorded once at signup, 99% filled. |
| 2 | `company_size_band` | WAIT | Overwritten each quarter, and corrected by sales when a deal closes, so today's value can reflect the outcome. |
| 3 | `logins_day_1_to_7` | USE | Timestamped events, all within the first 7 days. |
| 4 | `billing_country` | LEAVE OUT | Comes from the payment form, so having a value mostly means the account reached payment. |
| 5 | `projects_created_day_1_to_7` | USE | Timestamped events, all within the first 7 days. |
| 6 | `prior_cancellations` | USE | Counts only cancellations before the trial started; 0 is a real value for new customers. |
| 7 | `subscription_plan` | LEAVE OUT | Today's plan name, 21% filled: it probably just shows who paid, which is what we are predicting. |
| 8 | `job_title_group` | USE | Set at signup and cannot be edited; treat the missing 8% as "unknown". |
| 9 | `first_ticket_sentiment` | WAIT | Typically added about three weeks after the ticket opens, so it is rarely available on day 7. |
| 10 | `fax_number` | LEAVE OUT | Only 0.3% filled, too few to learn from. |
| 11 | `paid_accounts_same_domain` | USE | Rebuilt as of the trial start date. Don't count shared domains such as gmail.com as one company. |
| 12 | `total_sessions` | WAIT | Lifetime counter that includes sessions after day 7, and accounts that paid keep adding to it. |
| 13 | `teammates_invited_day_1_to_7` | USE | Timestamped events, all within the first 7 days. |
| 14 | `nps_score` | LEAVE OUT | Survey goes out on day 45, after both the prediction and the outcome. |
| 15 | `trial_start_weekday` | USE | Fixed when the trial starts; probably a weak signal, but safe. |

**What would unblock the WAIT fields**

- `company_size_band`: find a change history or old CRM snapshots that give the value as of day 7. If there are none, start saving a day-7 copy now for future training.
- `first_ticket_sentiment`: if the original ticket text and opening time are kept, score the text automatically for tickets opened by day 7. Use the same scoring for past and live trials.
- `total_sessions`: recount sessions up to day 7 from timestamped events, if sessions are logged. It may add little beyond `logins_day_1_to_7`.

**Before training**

- Run the prediction at the end of day 7, so the three day 1 to 7 counts cover the same period in training and in live use.
- Decide what to do with accounts that already pay by day 7. I would exclude them, since there is nothing left to predict.

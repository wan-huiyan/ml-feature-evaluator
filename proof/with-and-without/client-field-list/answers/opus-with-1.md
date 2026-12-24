Use 8 of the 15 fields now, hold 2, and leave out 5. The test for each was whether the value in today's warehouse is the same one you would have seen at the end of day 7 of the trial. Several well-filled fields fail it because they are overwritten later, or only exist once someone pays.

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | `signup_channel` | USE | Recorded once at signup, so it is known on day 7. |
| 2 | `company_size_band` | WAIT | Only the current value is kept, and sales correct it when a deal closes, so it can reveal who paid. Needs the value as of day 7. |
| 3 | `logins_day_1_to_7` | USE | Counted from timestamped events inside the window. |
| 4 | `billing_country` | LEAVE OUT | Collected on the payment form, so having a value largely means the account paid or was about to. |
| 5 | `projects_created_day_1_to_7` | USE | Counted from timestamped events inside the window. |
| 6 | `prior_cancellations` | USE | Counts only cancellations before the trial started; 0 is a real value for new customers. |
| 7 | `subscription_plan` | LEAVE OUT | Filled for only 21%, which looks like the accounts that paid: it is effectively the answer. |
| 8 | `job_title_group` | USE | Chosen at signup and cannot be edited afterwards. |
| 9 | `first_ticket_sentiment` | LEAVE OUT | Scored when the ticket closes, typically three weeks after opening, so it is almost never there on day 7. |
| 10 | `fax_number` | LEAVE OUT | Filled for 0.3%; effectively empty. |
| 11 | `paid_accounts_same_domain` | USE | Rebuilt from the billing log as of the trial start day. |
| 12 | `total_sessions` | WAIT | The lifetime counter includes sessions after day 7, and paying accounts keep adding to it. Needs a count that stops at day 7. |
| 13 | `teammates_invited_day_1_to_7` | USE | Counted from timestamped events inside the window. |
| 14 | `nps_score` | LEAVE OUT | The survey goes out on day 45, after both the prediction and the outcome. |
| 15 | `trial_start_weekday` | USE | Fixed when the trial starts. |

**What would release the two WAIT fields**

- `company_size_band`: ask whether the CRM keeps a change history. If so, use the value as of day 7. If not, start saving it on day 7 of every new trial and add it once enough trials have built up.
- `total_sessions`: check whether sessions can be counted from the event log for days 1 to 7. This is low priority, as it may add little beyond `logins_day_1_to_7`.

**Check before training**

- Decide what to do with accounts that already pay by day 7. Their outcome is already known, so I would exclude them from both training and scoring.
- Confirm that `subscription_plan` and `billing_country` are filled mainly for paying accounts. I inferred this from the descriptions and fill rates, not from the data.

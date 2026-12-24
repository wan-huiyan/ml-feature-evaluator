The test for each field: would the value we pull today be what we knew on day 7 of that trial? Result: 8 use, 2 wait, 5 leave out.

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | signup_channel | USE | Fixed at signup. |
| 2 | company_size_band | WAIT | Overwritten later, including when a deal closes, so it can reveal the outcome. Needs the value as it stood on day 7. |
| 3 | logins_day_1_to_7 | USE | Timestamped and limited to the first week. |
| 4 | billing_country | LEAVE OUT | Comes from the payment form, so merely having it signals payment. |
| 5 | projects_created_day_1_to_7 | USE | Timestamped and limited to the first week. |
| 6 | prior_cancellations | USE | Counts only history before the trial. |
| 7 | subscription_plan | LEAVE OUT | Filled for 21%, apparently those who bought a plan, so it is likely the answer itself. |
| 8 | job_title_group | USE | Set at signup and cannot change; treat blank as its own group. |
| 9 | first_ticket_sentiment | LEAVE OUT | Usually scored about three weeks after the ticket opens, too late for day 7, and no score date is stored. |
| 10 | fax_number | LEAVE OUT | Filled for only 0.3%. |
| 11 | paid_accounts_same_domain | USE | Rebuilt as of trial start; set public email domains such as gmail.com aside. |
| 12 | total_sessions | WAIT | Includes sessions after day 7. Needs a day 1 to 7 count rebuilt from timestamped records, if they exist. |
| 13 | teammates_invited_day_1_to_7 | USE | Timestamped and limited to the first week. |
| 14 | nps_score | LEAVE OUT | Collected on day 45, after the outcome is known. |
| 15 | trial_start_weekday | USE | Known from the first day. |

Two things to settle when building it:

- Decide what to do with accounts that have already paid by day 7. There is nothing left to predict for them, so I would exclude them from training and scoring.
- Test the model on trials that started later than the ones it learned from, to get a realistic idea of how it will perform on new trials.

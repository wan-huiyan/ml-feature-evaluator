Use 8 fields now, hold 2, and leave out 5. The test for each was: would we have known this exact value at the end of day 7? Values pulled today for last year's trials can include things that happened later, which would make the model look good in testing and fail in use.

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | signup_channel | USE | Recorded once at signup; 99% filled. |
| 2 | company_size_band | WAIT | Kept up to date, so today's value may date from after day 7. Needs the value as it stood on day 7. |
| 3 | logins_day_1_to_7 | USE | Counted from dated events inside the window. |
| 4 | billing_country | LEAVE OUT | 22% filled, almost the same as subscription_plan; probably entered when people pay, so it gives away the answer. |
| 5 | projects_created_day_1_to_7 | USE | Counted from dated events inside the window. |
| 6 | prior_cancellations | USE | Only counts events before the trial; 0 is a real value. |
| 7 | subscription_plan | LEAVE OUT | 21% filled; appears to be set when the account pays, so it is effectively the answer. |
| 8 | job_title_group | USE | Set at signup and cannot be edited; 92% filled. Treat blanks as their own group. |
| 9 | first_ticket_sentiment | WAIT | Scored after the ticket closes, which may be after day 7. Needs the date of the score. |
| 10 | fax_number | LEAVE OUT | 0.3% filled, and no useful meaning. |
| 11 | paid_accounts_same_domain | USE | Rebuilt as of the trial start date. Set shared domains such as gmail.com aside. |
| 12 | total_sessions | LEAVE OUT | Lifetime counter that includes sessions after day 7, and paying accounts keep adding to it. Field 3 covers early activity. |
| 13 | teammates_invited_day_1_to_7 | USE | Counted from dated events inside the window. |
| 14 | nps_score | LEAVE OUT | The survey goes out on day 45, after the outcome is known. |
| 15 | trial_start_weekday | USE | Fixed at trial start. Probably a weak signal, but safe. |

What would move the two WAIT fields to USE
- company_size_band: a change history or old snapshots giving the day 7 value for last year's trials. If neither exists, start saving the value on day 7 now, for a later version.
- first_ticket_sentiment: a date for when each score was set. Keep only scores set by the end of day 7 and treat the rest as "no score yet". Then check how many remain, because 40% will shrink.

Please confirm with the client's team
- When are billing_country and subscription_plan filled in? I inferred this from the fill rates. If billing_country turns out to be collected at signup, it can be reconsidered.

Two things to settle before training
- Run the prediction after day 7 has ended, so the "day 1 to 7" counts are complete, as they are in the training data.
- Decide what to do with accounts that already pay by day 7. I would exclude them from both training and scoring, since there is nothing left to predict.

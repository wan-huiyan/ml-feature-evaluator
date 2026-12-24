The main test for each field: will the value pulled today match what was known on day 7 of that trial?

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | signup_channel | USE | Fixed at signup. |
| 2 | company_size_band | WAIT | Overwritten later, including by sales at deal close; needs day-7 history. |
| 3 | logins_day_1_to_7 | USE | Timestamped and limited to days 1-7. |
| 4 | billing_country | LEAVE OUT | Comes from the payment form, so having a value gives away payment. |
| 5 | projects_created_day_1_to_7 | USE | Timestamped and limited to days 1-7. |
| 6 | prior_cancellations | USE | Known before the trial; zero is a real value. |
| 7 | subscription_plan | LEAVE OUT | Today's plan name largely reflects the outcome you are predicting. |
| 8 | job_title_group | USE | Set at signup and cannot change. |
| 9 | first_ticket_sentiment | LEAVE OUT | Score typically arrives about three weeks after the ticket opens, too late for day 7. |
| 10 | fax_number | LEAVE OUT | Only 0.3% filled; too sparse to be worth it. |
| 11 | paid_accounts_same_domain | USE | Rebuilt as of trial start. |
| 12 | total_sessions | WAIT | Includes sessions after day 7; rebuild from dated session records, if they exist. |
| 13 | teammates_invited_day_1_to_7 | USE | Timestamped and limited to days 1-7. |
| 14 | nps_score | LEAVE OUT | Collected on day 45, after the outcome. |
| 15 | trial_start_weekday | USE | Known when the trial starts. |

That gives 8 to use, 2 to wait on and 5 to leave out.

Two checks while building:

For field 11, treat public email domains (gmail.com and the like) separately, or unrelated people will look like colleagues.

For fields 4 and 7, low fill (22% and 21%) is the warning sign. They might look predictive in testing, but that accuracy would not carry over to live day-7 scoring. A billing country or plan captured before day 7 for every trial would be a different field and could be reconsidered.

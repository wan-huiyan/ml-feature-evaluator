The test for each field: would the value pulled today match what was known at the end of day 7 of that trial?

| Field | Decision | Reason |
|---|---|---|
| signup_channel | USE | Recorded once at signup, 99% filled. |
| company_size_band | WAIT | Overwritten by enrichment and sales; needs dated history to recover the day-7 value. |
| logins_day_1_to_7 | USE | Timestamped and limited to the window. |
| billing_country | LEAVE OUT | 22% filled, close to subscription_plan's 21%; probably entered on paying, which would leak the outcome. |
| projects_created_day_1_to_7 | USE | Timestamped and limited to the window. |
| prior_cancellations | USE | Counts only events before the trial started. |
| subscription_plan | LEAVE OUT | Today's plan name largely reflects whether the account paid, which is what you are predicting. |
| job_title_group | USE | Fixed at signup, 92% filled. |
| first_ticket_sentiment | WAIT | Scored after ticket closure; needs the scoring date so only scores set by day 7 are used. |
| fax_number | LEAVE OUT | Only 0.3% filled. |
| paid_accounts_same_domain | USE | Rebuilt as of the trial start date. |
| total_sessions | WAIT | Lifetime total includes activity after day 7; recount days 1 to 7 from a timestamped session log, if one exists. |
| teammates_invited_day_1_to_7 | USE | Timestamped and limited to the window. |
| nps_score | LEAVE OUT | Collected on day 45, after both the prediction and the outcome. |
| trial_start_weekday | USE | Known from the start. |

That is 8 to use, 3 to wait on and 4 to leave out.

Two things to settle before training:
- Score only once day 7 has finished, so training and live counts cover the same period.
- Decide what to do with accounts that have already paid by day 7. Their outcome is largely known, so I would suggest excluding them from both training and scoring.

For the billing_country inference, you can check when the address is collected. If it is captured at signup for some accounts and kept with a timestamp, it could be reconsidered.

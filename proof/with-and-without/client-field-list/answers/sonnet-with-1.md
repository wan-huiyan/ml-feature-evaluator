The test for each field: would the value we pull today match what was known on day 7 of that trial?

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | signup_channel | USE | Fixed at signup, 99% filled. |
| 2 | company_size_band | WAIT | Overwritten later, including by sales. Needs dated history to recover the day-7 value. |
| 3 | logins_day_1_to_7 | USE | Timestamped and limited to the window. |
| 4 | billing_country | LEAVE OUT | At 22%, it is probably captured at payment, so it would reveal the outcome. A country recorded at signup could replace it. |
| 5 | projects_created_day_1_to_7 | USE | Timestamped and limited to the window. |
| 6 | prior_cancellations | USE | Uses only events before the trial started. |
| 7 | subscription_plan | LEAVE OUT | At 21%, it very likely records who subscribed, which is what we are predicting. |
| 8 | job_title_group | USE | Chosen at signup and cannot be edited. |
| 9 | first_ticket_sentiment | WAIT | Scored after ticket closure, possibly after day 7. Needs the scoring date, so only scores existing by day 7 are used. |
| 10 | fax_number | LEAVE OUT | Only 0.3% filled. |
| 11 | paid_accounts_same_domain | USE | Rebuilt as of trial start. |
| 12 | total_sessions | LEAVE OUT | Today's lifetime total includes activity after day 7, including use by subscribers. |
| 13 | teammates_invited_day_1_to_7 | USE | Timestamped and limited to the window. |
| 14 | nps_score | LEAVE OUT | Collected on day 45, after the day-30 outcome. |
| 15 | trial_start_weekday | USE | Known when the trial starts. |

Total: 8 USE, 2 WAIT, 5 LEAVE OUT.

Things to confirm:
- The day 1 to 7 counts include all of day 7, so run the prediction after day 7 ends. To score earlier in the day, cut the counts at that same time.
- My readings of billing_country and subscription_plan are inferences from their names and fill rates. Check when each is written.
- If early session activity matters beyond logins, rebuild a day 1 to 7 session count from timestamped session records, if they exist.

8 to use, 3 to wait, 4 to leave out. The main test: would the value we pull today match what we knew on day 7 of that trial?

| Field | Decision | Reason |
|---|---|---|
| 1. signup_channel | USE | Fixed at signup. |
| 2. company_size_band | WAIT | Overwritten later, including by sales at deal close. Needs the day-7 value from history. |
| 3. logins_day_1_to_7 | USE | Timestamped and limited to the first week. |
| 4. billing_country | LEAVE OUT | Comes from the payment form, so having it largely signals payment. |
| 5. projects_created_day_1_to_7 | USE | Timestamped and limited to the first week. |
| 6. prior_cancellations | USE | Known before the trial started; 0 is a real value. |
| 7. subscription_plan | LEAVE OUT | Only 21% filled; it appears to record the outcome we are predicting. |
| 8. job_title_group | USE | Chosen at signup and cannot change. |
| 9. first_ticket_sentiment | WAIT | Added about three weeks after the ticket opens. Needs scoring at opening, with a date. |
| 10. fax_number | LEAVE OUT | Almost always empty (0.3% filled). |
| 11. paid_accounts_same_domain | USE | Rebuilt as of trial start. Exclude free email domains. |
| 12. total_sessions | WAIT | Includes activity after day 7. Needs a day 1–7 count from dated session records. |
| 13. teammates_invited_day_1_to_7 | USE | Timestamped and limited to the first week. |
| 14. nps_score | LEAVE OUT | Survey goes out on day 45, after the outcome. |
| 15. trial_start_weekday | USE | Known when the trial starts. |

A high fill rate is not enough: company_size_band and total_sessions are nearly or fully filled, but today's values contain information from after day 7.

Two things to confirm with whoever owns the data: that subscription_plan really is set on payment, and whether any country is captured at signup. A signup-time country would be worth considering as a separate field.

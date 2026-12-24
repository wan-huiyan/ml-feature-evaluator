The main test is whether the value we pull today is what we would have known on day 7. A well-filled field can still fail it.

| Field | Decision | Reason |
|---|---|---|
| 1. signup_channel | USE | Fixed at signup. |
| 2. company_size_band | WAIT | Later refreshes and sales corrections overwrite it; needs the day-7 value from history or snapshots. |
| 3. logins_day_1_to_7 | USE | Timestamped and limited to the first week. |
| 4. billing_country | LEAVE OUT | Comes from the payment form, so having a value largely gives away the answer. |
| 5. projects_created_day_1_to_7 | USE | Timestamped and limited to the first week. |
| 6. prior_cancellations | USE | Counts only history from before the trial. |
| 7. subscription_plan | LEAVE OUT | At 21% filled, it appears to be set when someone pays, which is the outcome. |
| 8. job_title_group | USE | Chosen at signup and cannot change. |
| 9. first_ticket_sentiment | LEAVE OUT | Usually scored about three weeks after the ticket opens, too late for day 7. |
| 10. fax_number | LEAVE OUT | Only 0.3% filled. |
| 11. paid_accounts_same_domain | USE | Rebuilt as of trial start; exclude public email domains such as Gmail. |
| 12. total_sessions | WAIT | Lifetime total includes activity after day 7; needs a day 1–7 count from timestamped session records. |
| 13. teammates_invited_day_1_to_7 | USE | Timestamped and limited to the first week. |
| 14. nps_score | LEAVE OUT | Survey goes out on day 45, after the outcome. |
| 15. trial_start_weekday | USE | Known when the trial starts. |

That gives 8 to use, 2 to wait on and 5 to leave out.

Please confirm when subscription_plan gets filled in. If trial users choose a plan before paying, and we can recover what it was on day 7, it could be reconsidered.

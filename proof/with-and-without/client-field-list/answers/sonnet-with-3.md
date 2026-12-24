The main test is whether the value we pull today is what was known on day 7. If not, the model learns from information it won't have when it scores a live trial.

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | signup_channel | USE | Recorded once at signup; 99% filled. |
| 2 | company_size_band | WAIT | Overwritten over time; needs the value as it stood on day 7. |
| 3 | logins_day_1_to_7 | USE | Timestamped and limited to the first 7 days. |
| 4 | billing_country | WAIT | Only 22% filled, possibly entered at payment; check when it is captured. |
| 5 | projects_created_day_1_to_7 | USE | Timestamped and limited to the first 7 days. |
| 6 | prior_cancellations | USE | Counts only events before the trial started. |
| 7 | subscription_plan | LEAVE OUT | 21% filled and likely set on subscribing, so it gives away the answer. |
| 8 | job_title_group | USE | Fixed at signup. |
| 9 | first_ticket_sentiment | WAIT | Scored after ticket closure; needs a scoring date so only scores available by day 7 count. |
| 10 | fax_number | LEAVE OUT | Only 0.3% filled. |
| 11 | paid_accounts_same_domain | USE | Rebuilt as of trial start. |
| 12 | total_sessions | WAIT | Includes activity after day 7; rebuild as a day 1-7 count if session history exists. |
| 13 | teammates_invited_day_1_to_7 | USE | Timestamped and limited to the first 7 days. |
| 14 | nps_score | LEAVE OUT | Collected on day 45, after the day-30 outcome. |
| 15 | trial_start_weekday | USE | Known from the start; may add little. |

That makes 8 USE, 4 WAIT and 3 LEAVE OUT.

Before building:
- Define day 7 precisely, and score only once that window has closed.
- Exclude accounts that have already paid by the scoring point, both in training and in live use.
- For paid_accounts_same_domain, exclude public email domains such as gmail.com, where sharing a domain says nothing about sharing a company.

The concerns about billing_country and subscription_plan are inferences from their descriptions and low fill rates. Ask the team when each is written.

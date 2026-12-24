The test I applied: would the value we pull today be the same value we knew on day 7? If not, the model learns from the future and will look better in testing than in use.

| Field | Decision | Reason |
|---|---|---|
| signup_channel | USE | Fixed at signup. |
| company_size_band | WAIT | Updated over time; needs dated history giving the day-7 value. |
| logins_day_1_to_7 | USE | Timestamped and limited to the first week. |
| billing_country | WAIT | Only 22% filled, possibly entered at payment; check when it is captured. |
| projects_created_day_1_to_7 | USE | Timestamped and limited to the first week. |
| prior_cancellations | USE | History from before the trial started. |
| subscription_plan | LEAVE OUT | Likely set on subscribing, so it gives away the answer. |
| job_title_group | USE | Set at signup and cannot be edited. |
| first_ticket_sentiment | WAIT | Scored after ticket closure; keep only scores timestamped by day 7. |
| fax_number | LEAVE OUT | Almost empty (0.3%). |
| paid_accounts_same_domain | USE | Rebuilt as of trial start; exclude public email domains such as Gmail. |
| total_sessions | WAIT | Includes activity after day 7; recount days 1 to 7 from timestamped records, if they exist. |
| teammates_invited_day_1_to_7 | USE | Timestamped and limited to the first week. |
| nps_score | LEAVE OUT | Collected on day 45, after the prediction and the outcome. |
| trial_start_weekday | USE | Known when the trial starts. |

That gives 8 to use, 4 to wait on and 3 to leave out.

A high fill rate does not make a field safe: company_size_band and total_sessions are well filled but reflect today, not day 7.

Three things to settle before training:
- Accounts that have already paid by day 7 should be excluded, since there is nothing left to predict for them.
- Define "on a paid subscription by day 30" precisely, including someone who pays and then cancels or is refunded before day 30.
- Test on the most recent trials, training on earlier ones, to mimic how the model will be used.

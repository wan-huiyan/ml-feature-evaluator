Use 8 fields now, hold 2, and leave out 5. The test for each was whether the value we pull today is the same one we would have seen on day 7 of the trial. If it could have changed or been filled in later, the model would learn from information it won't have when it scores a live trial.

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | signup_channel | USE | Recorded once at signup, so known by day 7. |
| 2 | company_size_band | WAIT | Kept up to date, so today's value may be from after day 7. Needs the value as it stood on day 7. |
| 3 | logins_day_1_to_7 | USE | Timestamped and limited to the first 7 days. |
| 4 | billing_country | LEAVE OUT | Only 22% filled, probably because it is entered when someone pays. It would give away the answer. |
| 5 | projects_created_day_1_to_7 | USE | Timestamped and limited to the first 7 days. |
| 6 | prior_cancellations | USE | Counts only events before the trial started. 0 is a real value. |
| 7 | subscription_plan | LEAVE OUT | Only 21% filled, probably set when the account goes paid. That is the outcome we are predicting. |
| 8 | job_title_group | USE | Set at signup and can't be edited. Treat the 8% blanks as their own group. |
| 9 | first_ticket_sentiment | WAIT | Scored after the ticket closes, which may be after day 7. Needs the date each score was set. |
| 10 | fax_number | LEAVE OUT | 0.3% filled, too few to learn from. |
| 11 | paid_accounts_same_domain | USE | Rebuilt as of the trial start day. |
| 12 | total_sessions | LEAVE OUT | Lifetime count, so it includes use after day 7, and accounts that paid keep adding to it. Field 3 already covers early use. |
| 13 | teammates_invited_day_1_to_7 | USE | Timestamped and limited to the first 7 days. |
| 14 | nps_score | LEAVE OUT | The survey goes out on day 45, after the day-30 outcome. |
| 15 | trial_start_weekday | USE | Fixed when the trial starts. |

**What would release the two WAIT fields**

- **company_size_band:** ask whether the CRM keeps dated history. If it does, use the value as of day 7. If not, start saving a day-7 copy now for a future version.
- **first_ticket_sentiment:** ask for the date each score was set. Keep only scores set by day 7 and treat the rest as "no score yet". Then check that enough remain to be useful.

**To confirm with the client's team**

- **When are billing_country and subscription_plan filled in?** My reason for leaving them out is inferred from the low fill rates. If either turns out to be recorded by day 7 for paying and non-paying accounts alike, it can be reconsidered.

**When building**

- Score after day 7 has ended, so the three day 1 to 7 counts are complete for live trials, as they are in training.
- Decide what to do with accounts that already pay by day 7. I would drop them from training and scoring, since there is nothing left to predict.
- For paid_accounts_same_domain, handle public email domains such as gmail.com separately. Those accounts share a domain but not a company.

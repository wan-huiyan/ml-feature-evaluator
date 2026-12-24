Eight of the 15 fields can go in now, two need work first, and five should stay out.

The test for each field was whether the value we pull today is the same one we would have seen on day 7 of that trial. If it could have changed or been filled in later, the model would learn from information it won't have when it predicts.

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | signup_channel | USE | Recorded once at signup, 99% filled. |
| 2 | company_size_band | WAIT | Kept up to date, so today's value may be newer than day 7. Needs dated history, or a copy saved at day 7 from now on. |
| 3 | logins_day_1_to_7 | USE | Counted from timestamped events inside the window. |
| 4 | billing_country | LEAVE OUT | Only 22% filled, close to subscription_plan's 21%. It is probably entered when people pay, so it would give away the result. |
| 5 | projects_created_day_1_to_7 | USE | Counted from timestamped events inside the window. |
| 6 | prior_cancellations | USE | Counts only events before the trial started; 0 is a real value for new customers. |
| 7 | subscription_plan | LEAVE OUT | Appears to be filled when an account goes paid, which is the thing we are predicting. |
| 8 | job_title_group | USE | Set at signup and cannot be edited. Treat the 8% blank as "not given". |
| 9 | first_ticket_sentiment | WAIT | Scored after the ticket closes, which may be after day 7. Needs the scoring date; keep only scores that existed by day 7. |
| 10 | fax_number | LEAVE OUT | 0.3% filled, too few to learn from. |
| 11 | paid_accounts_same_domain | USE | Rebuilt as of the trial start date. |
| 12 | total_sessions | LEAVE OUT | Lifetime counter that includes sessions after day 7, and more for accounts that stayed. Logins in days 1 to 7 cover early activity. |
| 13 | teammates_invited_day_1_to_7 | USE | Counted from timestamped events inside the window. |
| 14 | nps_score | LEAVE OUT | The survey goes out on day 45, after both the prediction and the outcome. |
| 15 | trial_start_weekday | USE | Fixed at trial start. Probably a weak signal, but safe. |

Questions for the client's team:

1. company_size_band: is there a change history in the CRM, or are there old snapshots of the table? If not, start saving the day-7 value now and add the field at a later retrain.
2. first_ticket_sentiment: is the date of each score stored? If so, check how many trials had a score by day 7. It will be at most 40% and could be too few to help.
3. billing_country: when is it filled in? My reason is inferred from the fill rate. If it turns out to be collected before day 7, the decision is worth revisiting.

Two points for the build:

- Run the prediction at the end of day 7, because the activity counts include that whole day.
- Take the outcome (paid by day 30) from the dated billing event log, not from the plan shown on the account today. Decide too what to do with accounts that already paid by day 7, since there is nothing left to predict for them; I would exclude them.

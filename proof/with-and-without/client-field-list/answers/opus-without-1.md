Eight fields can go in now, two need work first, and five should stay out.

The test for each field was whether the value we pull today is the same value we would have seen on day 7 of the trial. If it was filled in or changed later, the model learns from information it will not have when it predicts.

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | signup_channel | USE | Recorded once at signup and never changed. |
| 2 | company_size_band | WAIT | Kept up to date, so today's value may postdate day 7. Needs dated history, or a copy saved at day 7 from now on. |
| 3 | logins_day_1_to_7 | USE | Counted from timestamped events inside the window. |
| 4 | billing_country | LEAVE OUT | Filled for only 22%, close to subscription_plan's 21%. It is probably entered at payment, so having a value gives away the answer. |
| 5 | projects_created_day_1_to_7 | USE | Counted from timestamped events inside the window. |
| 6 | prior_cancellations | USE | Counts only cancellations before the trial began. 0 is a true value for new customers. |
| 7 | subscription_plan | LEAVE OUT | Appears to be filled when an account goes paid, which is the outcome we are predicting. |
| 8 | job_title_group | USE | Set at signup and cannot be edited. Treat the 8% blank as its own group. |
| 9 | first_ticket_sentiment | WAIT | Scored after the ticket closes, which may be after day 7. Needs the scoring date, keeping only scores made by day 7. |
| 10 | fax_number | LEAVE OUT | Filled for 0.3%, too few to learn from. |
| 11 | paid_accounts_same_domain | USE | Rebuilt as of the trial start date. Check that shared domains such as gmail.com do not inflate it. |
| 12 | total_sessions | LEAVE OUT | Lifetime counter that includes sessions after day 7, and accounts that paid keep adding to it. Field 3 covers early activity. |
| 13 | teammates_invited_day_1_to_7 | USE | Counted from timestamped events inside the window. |
| 14 | nps_score | LEAVE OUT | The survey goes out on day 45, after both the prediction and the outcome. |
| 15 | trial_start_weekday | USE | Fixed when the trial starts. |

Questions for the client's team
1. Company size: is there a change history with dates? If so, we can use the value as it stood on day 7.
2. Ticket sentiment: is the date of each score stored? If so, count how many trials had a score by day 7. It will be at most 40%, and may be too few to help.
3. Billing country: when is it entered? If it is only at payment, it stays out. If you want country in the model, one captured at signup would be safe.

Before training
- Run the prediction after day 7 has ended, because the day 1 to 7 counts include all of that day.
- Take the outcome (paid by day 30) from the dated billing event log, not from the account's status today.
- Decide what to do with accounts that already paid by day 7. I would leave them out, since there is nothing left to predict.

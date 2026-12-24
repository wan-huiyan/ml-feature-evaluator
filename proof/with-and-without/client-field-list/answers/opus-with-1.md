Use 8 fields now, hold 3, and leave out 4. The main test was whether the value we pull today is the value we would have had on day 7. Several well-filled fields fail it, because they are overwritten or filled in later.

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | signup_channel | USE | Recorded once at signup; 99% filled. |
| 2 | company_size_band | WAIT | Kept up to date, so today's value may postdate day 7. Needs a change history or a snapshot from the time. |
| 3 | logins_day_1_to_7 | USE | Counted from timestamped events inside the window. |
| 4 | billing_country | WAIT | Only 22% filled, close to subscription_plan's 21%. It may be entered only when someone pays, which would give away the answer. Check when it is filled. |
| 5 | projects_created_day_1_to_7 | USE | Counted from timestamped events inside the window. |
| 6 | prior_cancellations | USE | Counts only events before the trial; 0 is a real value for new customers. |
| 7 | subscription_plan | LEAVE OUT | Appears to be filled when an account subscribes, so it is effectively the outcome we are predicting. |
| 8 | job_title_group | USE | Set at signup and cannot be edited; 92% filled. Treat blanks as their own group. |
| 9 | first_ticket_sentiment | WAIT | Scored after the ticket closes, which may be after day 7. Needs the scoring time, keeping only scores made by day 7. |
| 10 | fax_number | LEAVE OUT | 0.3% filled; practically empty. |
| 11 | paid_accounts_same_domain | USE | Rebuilt as of the trial start day. Handle shared domains such as gmail.com separately, as their counts mean nothing. |
| 12 | total_sessions | LEAVE OUT | Lifetime counter that includes activity after day 7, and accounts that paid keep adding to it. logins_day_1_to_7 covers early activity safely. |
| 13 | teammates_invited_day_1_to_7 | USE | Counted from timestamped events inside the window. |
| 14 | nps_score | LEAVE OUT | Survey goes out on day 45, after both the prediction and the outcome. |
| 15 | trial_start_weekday | USE | Fixed at trial start. |

What would settle the three WAIT fields
- company_size_band: ask whether the CRM keeps field history. If not, start saving a dated copy now for future training.
- billing_country: compare the date it was entered with day 7 and with the first payment. If it arrives with payment, leave it out. A country captured at signup would be a good replacement.
- first_ticket_sentiment: get the ticket opened and scored timestamps. After the day 7 cut, far fewer than 40% of accounts may have a score, so recheck the fill rate.

Before training
- Fix the exact cutoff, for example 7 x 24 hours after trial start, and use it for all three day 1 to 7 counts, in training and in live scoring.
- Decide what to do with accounts that already pay before day 7. I suggest removing them, since there is nothing left to predict.

These decisions rest on the field descriptions; I have not seen the data. If a model using only the 8 USE fields looks almost perfect, suspect that later information is still getting in.

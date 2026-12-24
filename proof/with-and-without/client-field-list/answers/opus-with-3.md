**Use 8 fields now, hold 2, and leave out 5.** The main test was whether the value we pull today is the one we would have seen on day 7 of the trial. Several fields fail it because they are filled or changed later, so the model would look accurate in training and then fail on live trials.

| # | Field | Decision | Reason |
|---|---|---|---|
| 1 | `signup_channel` | USE | Recorded once at signup; 99% filled |
| 2 | `company_size_band` | WAIT | Keeps being updated, so today's value may postdate day 7; needs the value as it stood on day 7 |
| 3 | `logins_day_1_to_7` | USE | Counted from dated events inside the window |
| 4 | `billing_country` | LEAVE OUT | 22% filled, probably because it is entered when someone pays, so it gives away the answer |
| 5 | `projects_created_day_1_to_7` | USE | Counted from dated events inside the window |
| 6 | `prior_cancellations` | USE | Counts only events before the trial; 0 is a real value |
| 7 | `subscription_plan` | LEAVE OUT | 21% filled, probably only for accounts that paid, so it is close to the outcome itself |
| 8 | `job_title_group` | USE | Fixed at signup; 92% filled |
| 9 | `first_ticket_sentiment` | WAIT | Scored after the ticket closes, which may be after day 7; needs the date of the score |
| 10 | `fax_number` | LEAVE OUT | 0.3% filled |
| 11 | `paid_accounts_same_domain` | USE | Rebuilt as of the trial start date |
| 12 | `total_sessions` | LEAVE OUT | Lifetime counter that includes sessions after day 7, and accounts that paid keep adding to it |
| 13 | `teammates_invited_day_1_to_7` | USE | Counted from dated events inside the window |
| 14 | `nps_score` | LEAVE OUT | Survey goes out on day 45, after the prediction and the outcome |
| 15 | `trial_start_weekday` | USE | Known at the start; probably a weak signal |

**What would release the two on hold**
- **`company_size_band`:** ask whether the CRM keeps a change history. If it does, rebuild the day-7 value for last year's trials. If not, start saving a day-7 copy now and use it once enough trials have built up.
- **`first_ticket_sentiment`:** ask whether the scoring date is stored. If it is, use only scores set by day 7 and treat the rest as "no score yet". Then recheck how many are filled, as it will be below 40%.

**Please check**
- **Fields 4 and 7:** my reason is inferred from the fill rates. Compare the paid rate for accounts with and without a value. If nearly all the filled ones paid, that confirms it. If you want country, use one captured at signup.
- **Field 11:** public email domains such as gmail.com would count unrelated accounts as colleagues. Set those to 0 or flag them.
- **Fields 3, 5 and 13:** make sure "day 1 to 7" is counted from each account's own trial start, and that the live prediction runs after day 7 ends.
- **Early payers:** decide what to do with accounts that already paid before day 7. I would remove them from training, since there is nothing left to predict.

**Next step:** build a first version on the 8 USE fields, and send the client's team the two questions about fields 2 and 9.

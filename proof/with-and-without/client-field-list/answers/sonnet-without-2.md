The main test is whether the value pulled today for a last-year trial matches what was known on day 7. If it changed later, the model learns from the future, looks good in testing and disappoints in use.

| Field | Decision | Reason |
|---|---|---|
| signup_channel | USE | Fixed at signup. |
| company_size_band | WAIT | Overwritten over time. Needs dated CRM history giving the day-7 value, or snapshots from now on. |
| logins_day_1_to_7 | USE | Timestamped and limited to the window. |
| billing_country | LEAVE OUT | Only 22% filled, so probably entered at payment, which would give away the answer. |
| projects_created_day_1_to_7 | USE | Timestamped and limited to the window. |
| prior_cancellations | USE | Event history from before the trial. |
| subscription_plan | LEAVE OUT | At 21% filled, it very likely records who went on to pay. |
| job_title_group | USE | Set at signup and cannot be edited. |
| first_ticket_sentiment | WAIT | Scored after the ticket closes, possibly after day 7. Needs a scoring timestamp, keeping only scores available by day 7. |
| fax_number | LEAVE OUT | Filled for only 0.3%. |
| paid_accounts_same_domain | USE | Rebuilt as of trial start. |
| total_sessions | LEAVE OUT | Includes sessions after day 7; logins already cover early activity. |
| teammates_invited_day_1_to_7 | USE | Timestamped and limited to the window. |
| nps_score | LEAVE OUT | Collected on day 45, after the outcome. |
| trial_start_weekday | USE | Known from the start. |

That gives 8 to use now, 2 to wait on and 5 to leave out.

Before training:
- **Who is scored:** decide what to do with accounts that have already paid or cancelled by day 7. I would exclude them, since there is little left to predict.
- **Outcome:** define "on a paid subscription on day 30" from the billing event log, not from the current account record.
- **Testing:** train on earlier trials and test on later ones.
- **Shared email domains:** for paid_accounts_same_domain, treat public domains such as gmail.com separately, or the count will mean nothing for those accounts.

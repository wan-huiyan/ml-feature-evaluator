Field | Decision | Reason
--- | --- | ---
1. signup_channel | USE | Recorded once at signup, so it is known on day 7.
2. company_size_band | WAIT | Today's value may have been refreshed or corrected after day 7, including at deal close. Needs the value as it stood then.
3. logins_day_1_to_7 | USE | Timestamped and limited to the first seven days.
4. billing_country | LEAVE OUT | Collected on the payment form, so having a value largely gives away payment. A country captured at signup would be a different field.
5. projects_created_day_1_to_7 | USE | Timestamped and limited to the first seven days.
6. prior_cancellations | USE | Counts only events before the trial started.
7. subscription_plan | LEAVE OUT | The 21% fill suggests it is set on payment (my inference). Reconsider only if it proves to be set, and kept unchanged, by day 7.
8. job_title_group | USE | Chosen at signup and cannot be edited.
9. first_ticket_sentiment | LEAVE OUT | Usually scored after day 7, and with only the score stored you cannot tell what was known by then.
10. fax_number | LEAVE OUT | Filled for only 0.3%, too few to be useful.
11. paid_accounts_same_domain | USE | Rebuilt as of the day the trial started.
12. total_sessions | WAIT | Today's lifetime total includes activity after day 7, including paid use. Needs a day 1 to 7 count from timestamped records.
13. teammates_invited_day_1_to_7 | USE | Timestamped and limited to the first seven days.
14. nps_score | LEAVE OUT | Surveyed on day 45, after both the prediction and the outcome.
15. trial_start_weekday | USE | Known when the trial starts.

Two things to confirm:

The day 1 to 7 counts are complete only at the end of day 7, so the model should score accounts after that point.

For field 7, ask the client's team when the plan name is written. My decision rests on the fill rate, not on anything they have said.

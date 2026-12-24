# Candidate fields (one row per trial account; "filled" is the share of last year's trials with a value)

1. `signup_channel`: how the account arrived (search, referral, ad, partner). Recorded once at signup. Filled 99%.
2. `company_size_band`: company size from the CRM account record. A quarterly enrichment job and the sales team both keep it up to date. Filled 96%.
3. `logins_day_1_to_7`: logins counted from the timestamped event log. Filled 100%.
4. `billing_country`: country on the account's billing address. Filled 22%.
5. `projects_created_day_1_to_7`: projects created, counted from the timestamped event log. Filled 100%.
6. `prior_cancellations`: earlier paid subscriptions this email address had cancelled before the trial started, counted from the billing event log. Filled 100% (0 for new customers).
7. `subscription_plan`: the plan name on the account. Filled 21%.
8. `job_title_group`: picked from a list on the signup form; it cannot be edited afterwards. Filled 92%.
9. `first_ticket_sentiment`: sentiment score for the account's first support ticket, set by a reviewer after the ticket is closed. Filled 40%.
10. `fax_number`: fax number from the signup form. Filled 0.3%.
11. `paid_accounts_same_domain`: number of other accounts on the same email domain that were paying on the day the trial started, rebuilt from the billing event log. Filled 100%.
12. `total_sessions`: lifetime session counter on the account record, increased after every session. Filled 100%.
13. `teammates_invited_day_1_to_7`: invitations sent, counted from the timestamped event log. Filled 100%.
14. `nps_score`: answer to the survey emailed on day 45. Filled 18%.
15. `trial_start_weekday`: derived from the trial start timestamp. Filled 100%.

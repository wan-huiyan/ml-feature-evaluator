Use 8 fields now, wait on 2 and leave out 5. The test for each: would we know this value on day 7, and does what we pull today for last year's trials match what we would have seen then?

#  | Field                        | Decision  | Reason
1  | signup_channel               | USE       | Fixed at signup.
2  | company_size_band            | WAIT      | Today's value may have been refreshed, or corrected by sales at deal close. Needs the value as of day 7.
3  | logins_day_1_to_7            | USE       | Timestamped, days 1 to 7 only.
4  | billing_country              | LEAVE OUT | Comes from the payment form, so having a value largely reveals the outcome.
5  | projects_created_day_1_to_7  | USE       | Timestamped, days 1 to 7 only.
6  | prior_cancellations          | USE       | Known before the trial starts.
7  | subscription_plan            | LEAVE OUT | Likely set on payment (filled 21%), which would give away the answer.
8  | job_title_group              | USE       | Picked at signup and cannot change.
9  | first_ticket_sentiment       | LEAVE OUT | Usually scored about three weeks after the ticket opens, too late for day 7.
10 | fax_number                   | LEAVE OUT | Almost always empty (0.3% filled).
11 | paid_accounts_same_domain    | USE       | Rebuilt as of trial start.
12 | total_sessions               | WAIT      | Includes sessions after day 7. Recount days 1 to 7 from timestamped session records, if they exist.
13 | teammates_invited_day_1_to_7 | USE       | Timestamped, days 1 to 7 only.
14 | nps_score                    | LEAVE OUT | Collected on day 45, after the outcome.
15 | trial_start_weekday          | USE       | Known on day 1.

Things to check:

- Company size: if no past values are stored, start saving a dated copy now.
- Plan: please confirm when it is written. If trial users choose a plan before day 7 and we can recover that choice, it could be reconsidered.
- Same-domain accounts: exclude shared email providers such as gmail.com, or unrelated customers will be counted together.
- Ticket sentiment: a different field, scored automatically from ticket text available by day 7, could be tested later.
- Who gets scored: decide how to treat accounts that have already paid or cancelled by day 7. I would leave them out of training and scoring, since their result is largely known.

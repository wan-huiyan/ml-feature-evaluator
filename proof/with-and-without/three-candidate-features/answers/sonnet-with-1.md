Add contract_discount_pct only. Leave out account_health_rating as it stands, and engagement_index.

contract_discount_pct: add it. It lifts cross-validated AUC from 0.741 to 0.763. That +0.022 is nearly four times the 0.006 spread across folds. You tested the value in force on 1 June, and all 12 sampled customers have a discount row from before that date. Four also have a later row, three of them with a different discount (C1077, C1299, C1410). So the pipeline must always take the value in force on the scoring date, never the latest one.

account_health_rating: do not add it yet, even though it looks by far the strongest (0.868 with it added). For 9 of the 12 customers, the stored value was last changed after 1 June, between 13 June and 20 August, inside the period you are predicting. You tested with today's value, so the model may be seeing information that did not exist when it had to predict. Neither 0.868 nor its 0.83 on its own can be trusted. All 12 rows were created before 1 June, so creation dates would not reveal this.

The log does not say why the ratings changed or what they were on 1 June. Ask whether a history of rating changes exists. If it does, rebuild the rating as of 1 June and retest. Do not just drop or blank the late-changed customers: which ratings got rewritten may itself be related to who cancelled.

engagement_index: not worth adding. Its timing is fine: all 12 values were written on 31 May and not changed since. But it moves AUC only from 0.741 to 0.742, which is indistinguishable from noise. My guess is that it repeats what logins and active days already tell the model.

Before you build the discount feature:

1. The log is a sample of 12. Run the same date check on every training row, including for old rows edited after 1 June.
2. Rows are not purely added: C1188's first discount row, created in November 2024, was changed on 20 April 2025. That is harmless for a 1 June score, but it matters if you train on earlier dates.
3. The 0.006 is the variation between folds, not the uncertainty of the gain. Comparing the two models fold by fold would confirm it.
4. Everything rests on one scoring date. If you can, test on a second date.

I did not check the dates behind the four features already in the model.

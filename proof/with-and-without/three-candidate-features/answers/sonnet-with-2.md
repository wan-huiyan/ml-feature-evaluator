Add contract_discount_pct only.

The question for each feature is whether its value was already known on 1 June 2025, and then whether it improves on today's model (cross-validated AUC 0.741, fold standard deviation 0.006).

1. contract_discount_pct: add
With it the AUC is 0.763, a gain of 0.022, more than three times the spread across folds. It looks weakest on its own (0.60), but it brings information the model does not already have.

The timing holds up in the sample: all 12 customers have a discount recorded before 1 June. Four also have a later row, three of them with a different discount. That is fine as long as you always take the value in force on the scoring date, as your test did. Pulling the latest value would leak future information, so training and live scoring both need that date rule.

One check before you build: at least one row was edited in place (customer C1188, created November 2024, changed April 2025). Confirm on the full table that no row used for 1 June was changed after that date.

2. account_health_rating: do not add as it stands
The jump to 0.868 is not trustworthy. For 9 of the 12 customers, the stored rating was last changed after 1 June (between 13 June and 20 August), inside the period you are trying to predict. The test used today's value, so it may well reflect what happened to the customer, such as a rating dropping as they moved towards cancelling.

The creation dates all fall before June, but they do not show when the current rating was written.

Do not rescue it by keeping only the unchanged customers or blanking the others, since which ratings get rewritten may itself depend on the outcome. If you can find a history of rating changes, rebuild it as of 1 June and retest. If not, start saving dated copies now for a later test.

3. engagement_index: not worth adding
All 12 values were written on 31 May, so timing is not the problem. The gain is: 0.741 to 0.742, well within the noise. Its solo score of 0.71 beats every current feature, but it is built from session activity, which logins_30d and active_days_30d probably already capture.

Limits
The write log covers 12 customers, so run the same date comparison on everyone. I only have summary scores, not fold-by-fold results or the underlying data, so I have not rerun the models or tested the discount gain for statistical significance.

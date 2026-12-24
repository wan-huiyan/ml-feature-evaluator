Add contract_discount_pct only. Leave out account_health_rating and engagement_index, for different reasons.

contract_discount_pct: add it
It was tested with the value in force on 1 June 2025, and cross-validated AUC rose from 0.741 to 0.763. That gain of 0.022 is well above the 0.006 variation across folds. The write log supports the lookup: all 12 sampled customers have a row that existed before 1 June, and later changes appear as new rows (4 customers have one).

When you build training and live scoring data, take the row in force on the scoring date, not the latest row. One older row (C1188) was edited in place in April 2025. That doesn't affect this test, but ask the table's owner whether old rows can be edited.

account_health_rating: don't add it on this evidence
The jump to 0.868 is not trustworthy. The test used today's stored value, and the sample shows one row per customer, updated in place. For 9 of the 12, the value last changed between 13 June and 20 August, inside the period you are trying to predict. The model was probably seeing information that did not exist on 1 June, possibly ratings that moved because the customer was already leaving.

This doesn't show the rating is useless, only that we don't know what it is worth. If a history table or audit log can give the values as they stood on 1 June, retest with those. If not, start saving dated snapshots and test it on a later scoring date. Keeping only customers whose rating hasn't changed would not be a fair test.

engagement_index: don't add it
The timing looks fine in the sample: all 12 values were written on 31 May 2025 and not changed since, so using today's value did no harm there. The problem is that it adds almost nothing, 0.741 to 0.742, which is well within the variation across folds. Its 0.71 on its own is probably information the model already gets from logins and active days.

If you revisit it, first check that it is still being refreshed. A single write date for every sampled customer could mean a one-off load, which would not be available for future scoring.

The timing checks rest on a sample of 12 customers, so it is worth running the same date checks on the full table before release.

Add contract_discount_pct. Leave out account_health_rating for now, even though it has the best score, and leave out engagement_index.

The question for each one is whether the value we tested was already known on 1 June 2025, and if so, whether it improves the model.

contract_discount_pct: add
It raises the cross-validated AUC from 0.741 to 0.763. That gain of 0.022 is well above the 0.006 spread across folds. It was tested with the discount in force on 1 June. The log shows this is possible, because a later discount gets its own row and the old one is kept. Four of the 12 sampled customers have a new row after 1 June (C1077, C1188, C1299, C1410), and all 12 have a row from before it. When you build the feature, always take the row in force on the scoring date, never the latest one.

account_health_rating: do not add yet
The jump to 0.868 can't be trusted. It was tested with today's stored value, and in the sample 9 of 12 ratings were last changed after 1 June, between 13 June and 20 August. That is inside the 90 days we are trying to predict. A rating changed in that period may reflect the customer cancelling, or being about to. The model would then be learning from something it could not have known on 1 June, and would do worse in real use than the test suggests.

The log doesn't prove that this caused the whole gain. The rating may still be useful, but this test can't tell us. The table holds one row per customer and the log doesn't show the earlier values, so the 1 June ratings can't be rebuilt from these files.

engagement_index: do not add
It was also tested with today's stored value, but here that does no harm: all 12 sampled values were written on 31 May 2025 and have not changed since. The problem is that it adds almost nothing. AUC goes from 0.741 to 0.742, far less than the 0.006 spread across folds. It scores 0.71 alone, but it is built from session activity, which logins_30d and active_days_30d probably already cover. The sampled values also haven't been refreshed since 31 May, which would be a problem for live scoring.

What to do next
1. Add contract_discount_pct and confirm that the gain appears in most folds, not just on average.
2. Ask whoever owns the account health rating whether past values are kept anywhere, such as an audit table or old backups. If they are, retest with the rating as it stood on 1 June. If not, start saving a dated copy now and test it on a later scoring date.
3. Ask your colleague to run the date check on all customers. The log is only a 12-customer sample. It is enough to reject the health rating test, but the full table should confirm that the discount history is complete.

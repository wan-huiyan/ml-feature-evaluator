Add contract_discount_pct. Leave out the other two: account_health_rating because its test result can't be trusted, and engagement_index because it adds nothing.

contract_discount_pct: add
Cross-validated AUC goes from 0.741 to 0.763. That gain of 0.022 is well above the 0.006 spread across folds. It was tested with the discount in force on 1 June 2025, so the model only saw what you would have known that day. The log supports this: when a discount changes after 1 June, a new row is added and the old one is kept. That happened for 4 of the 12 sampled customers (C1077, C1188, C1299, C1410), and all 12 have a row dated before 1 June.

When you build it, always take the row in force on the scoring date, not the latest row. The latest row could include a discount agreed after 1 June, perhaps to stop someone leaving.

account_health_rating: don't add
It has the best score, 0.868, but it was tested with today's stored value, and that value is overwritten when it changes. In the sample, 9 of 12 customers had their rating changed after 1 June, some as late as 19 and 20 August. So the model was probably given information from the same 90 days it is meant to predict. A rating may even have been changed because the customer was cancelling. When you score customers for real, that information won't exist yet, so expect much less than 0.868. How much less can't be worked out from these files.

The rating may still be useful. Ask the warehouse team whether they keep past values. If they do, retest with the rating as it stood on 1 June. If not, start saving a dated copy now and test it on a later scoring date.

engagement_index: don't add
The timing is fine: all 12 sampled values were written on 31 May 2025 and haven't changed since. But AUC only moves from 0.741 to 0.742, far less than the spread across folds. It scores 0.71 on its own, but it is built from session activity, which the model probably already covers through logins and active days. It would be one more thing to maintain for no visible gain.

Before you ship
1. Compare the model with and without the discount fold by fold, to confirm the gain isn't coming from one or two folds.
2. The log is a sample of 12 customers. Run the same date check on the full table: every customer should have a discount row in force on 1 June, and no later row should have been used.
3. If you can, repeat the test on a second scoring date, since everything here rests on one.

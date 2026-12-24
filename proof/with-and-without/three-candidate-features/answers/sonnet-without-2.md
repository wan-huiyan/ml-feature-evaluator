Add contract_discount_pct only. The candidate with by far the biggest gain, account_health_rating, is the one I would trust least.

account_health_rating: do not add. It was tested with today's stored value, and the value is overwritten in place. In your sample, 9 of 12 customers had their rating changed after 1 June 2025 (all except C1077, C1225 and C1336). The test therefore used information that did not exist at scoring time, some of it from inside the 90 days you are predicting. A rating that reacts to a customer's behaviour as they leave would explain the jump from 0.741 to 0.868, and its 0.83 on its own, though the log shows only when values changed, not why.

This does not show the rating is useless. If an audit history or old snapshot can give you the values as they stood on 1 June, retest with those. If not, start saving dated copies and test it on a later scoring date.

engagement_index: do not add. Its timing looks fine, since all 12 sampled values were created on 31 May and not changed since. The problem is that it adds almost nothing: 0.741 to 0.742, against a spread of 0.006 across folds. Its 0.71 on its own is probably overlapping with logins and active days, which the model already has.

contract_discount_pct: add. It was tested with the value in force on 1 June, and the log supports that this can be reconstructed. Later changes appear as new rows (C1077, C1188, C1299 and C1410), with the earlier rows still there. All 12 customers have a row that was created and last changed before 1 June. The gain, 0.741 to 0.763, is more than three times the fold spread.

Before you ship it:

1. Make sure the training and scoring code selects the discount in force on the scoring date, not the latest row. Taking the latest row would bring in discounts agreed afterwards.
2. Run the same date check on the full table, as this is only a sample of customers.
3. Check that the gain holds fold by fold, and ideally on a second scoring date.

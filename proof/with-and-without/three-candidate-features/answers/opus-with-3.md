Add contract_discount_pct. Leave out account_health_rating, even though it has the best score, and skip engagement_index.

The main test is whether each value was already known on 1 June 2025, when the model has to make its prediction. After that, it is whether the feature improves the model by more than noise.

account_health_rating: no, not as stored
- AUC goes from 0.741 to 0.868, but that was tested with today's stored value.
- In your sample, 9 of 12 customers had their rating last changed after 1 June, between 13 June and 20 August. That is inside the 90 days you are predicting.
- So the rating may reflect customers cancelling or preparing to cancel. The model would not have that information in real use, so the 0.868 can't be trusted.
- The rows were all created before June, which looks safe, but the value was overwritten later.
- Don't fix this by blanking the late values or keeping only unchanged customers. Which ratings changed may itself depend on who cancelled.
- It may still be a good feature. If a change history exists, rebuild the rating as it stood on 1 June and retest. If not, start saving dated copies now.

engagement_index: no, it adds nothing measurable
- Timing looks fine: all 12 sampled values were last written on 31 May.
- AUC only goes from 0.741 to 0.742. That 0.001 gain is far smaller than the 0.006 variation between folds.
- It scores 0.71 alone, but it is built from session activity, which logins_30d and active_days_30d probably already cover.

contract_discount_pct: yes
- AUC goes from 0.741 to 0.763. That 0.022 gain is more than three times the variation between folds.
- It is the weakest of the three alone (0.60), but it adds the most of the two whose timing holds up. It probably tells the model something the activity features don't.
- All 12 sampled customers have a value written before 1 June. Four also have a later one (C1077, C1188, C1299, C1410), but these are separate new rows, so the earlier value is preserved. The test used the value in force on 1 June, which is the right one.

When you build it, always take the discount in force on the scoring date, never the latest one. For C1299, that means 15, not the 25 added on 11 August.

Before it goes live:
1. Run the same date check on all customers. This sample is only 12, so it is enough to rule out the health rating as stored, but not to prove the discount is clean everywhere.
2. Confirm that discount changes always create a new row, and that rows are not backdated or edited later. C1188's first row was edited in place on 20 April. That was before 1 June, so it does no harm here, but it shows edits can happen.
3. Compare the model with and without the discount fold by fold, to confirm the gain is consistent.

I worked only from the two files and did not rerun the model.

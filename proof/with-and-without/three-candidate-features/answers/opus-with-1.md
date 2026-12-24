Add contract_discount_pct. Leave out the other two: account_health_rating as it is stored now, and engagement_index.

account_health_rating: no, despite the best score
It lifts the model from 0.741 to 0.868, but that number can't be trusted. It was tested with today's stored value, and in your sample 9 of 12 customers had that value last changed after 1 June 2025, between 13 June and 20 August. That is inside the 90 days you are predicting, so the rating may already reflect customers cancelling or preparing to. The model would not have had those values on 1 June.

The row_created_at dates are all before June, which makes the field look safe. They only show when the row was first made, not when the current rating was written.

Don't fix this by keeping only the customers whose rating wasn't changed, or by blanking the rest. Whether a rating was changed may itself be linked to cancelling. The real fix is a history of the rating, so you can take each customer's value as of 1 June and test again. It may still be useful, but these files can't tell you.

engagement_index: no, it adds almost nothing
The dates are fine: all 12 sampled values were last changed on 31 May 2025. But the model only moves from 0.741 to 0.742. That 0.001 gain is far smaller than the 0.006 variation between folds. It scores 0.71 alone, but it is built from session activity, and the model already has logins and active days. The likely reason is that it repeats what they say. It isn't worth another field to maintain.

contract_discount_pct: yes
It has the weakest score alone of the three (0.60), but it lifts the model from 0.741 to 0.763. That 0.022 gain is more than three times the variation between folds, so it seems to bring something the model lacks.

The dates hold up too. All 12 sampled customers have a value written before 1 June. Four of them (C1077, C1188, C1299, C1410) also have a later row, but the later value was added as a new row and the earlier one was kept. The test used the value in force on 1 June, which is the right one.

When you build it, always take the latest value written on or before the scoring date, never simply the latest row. Otherwise you create the same problem as the health rating.

Before it goes live
1. The log is a sample of 12 customers. Run the same date check on everyone. For the discount, look for rows created before 1 June but changed after it. One sampled row (C1188) was edited in place, in April. That was before the scoring date, so it does no harm, but it shows that edits can happen.
2. Compare the model with and without the discount on the same folds, and check that the gain appears in most of them. I only have the averages.
3. Ask your colleague whether the warehouse keeps a history of the health rating. If it does, that is the next one to test.

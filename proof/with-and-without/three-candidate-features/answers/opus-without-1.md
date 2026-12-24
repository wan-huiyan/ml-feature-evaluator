Add contract_discount_pct. Leave out account_health_rating and engagement_index.

The model scores customers as of 1 June 2025, so a feature is only fair if its value was already known on that date. It then has to improve on the current model's cross-validated AUC of 0.741.

contract_discount_pct: add it
- It was tested with the value in force on 1 June, which is the right value.
- The log supports this. When a discount changes, a new row is added and the old one is kept. Four of the 12 sampled customers had a new row after 1 June, and in each case the earlier row is still there. No older row was edited after 1 June.
- AUC rises from 0.741 to 0.763. That gain of 0.022 is more than three times the spread across folds (0.006).
- In production, use the row in force on the scoring date, not the latest row.

account_health_rating: do not add it, despite the best score
- It was tested with today's stored value, and the log shows one row per customer with a last-changed date. In 9 of the 12 sampled customers, that date is after 1 June, some as late as August.
- So for most of the sample, the test used a rating set during the 90 days we are trying to predict. It may have been lowered because the customer was cancelling or had already cancelled. The files can't show whether that happened, but the 0.868 can't be trusted either way.
- The rating might still be useful. To find out, ask whether the warehouse or the account system keeps past ratings. If so, rebuild the value as of 1 June and retest. If not, start saving a dated copy now and test it on a later scoring date.
- Don't retest only on customers whose rating hasn't changed since 1 June. They may differ from the rest.

engagement_index: do not add it
- The timing looks fine. Although it was also tested with today's stored value, all 12 sampled values were written on 31 May and haven't changed since.
- It adds almost nothing: 0.741 to 0.742, well inside the fold spread. Its 0.71 on its own looks good, but it is built from session activity, which the model probably already captures through logins and active days.
- Every sampled row was created on 31 May, so there may be no earlier history if you ever want to train on other scoring dates.

Before you ship the discount feature
1. Run the log check on all customers. Twelve is a small sample. Look for any discount row created on or before 1 June but changed after it. Rows can be edited in place: C1188's was, on 20 April, which is harmless because it was before 1 June.
2. Compare the two models fold by fold. The 0.006 is the spread of the scores, not of the improvement, so confirm that the gain appears in most folds.

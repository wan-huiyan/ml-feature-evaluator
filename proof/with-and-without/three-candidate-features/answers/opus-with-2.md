Add contract_discount_pct. Leave out account_health_rating as it is stored today, and leave out engagement_index.

contract_discount_pct: yes.
It lifts cross-validated AUC from 0.741 to 0.763. That gain of 0.022 is well above the 0.006 spread across folds. It was also tested the right way, with the value in force on 1 June 2025. Four of the 12 sampled customers have a discount row dated after 1 June, but those are separate, later rows. All 12 also have a value written before 1 June, so the scoring-date value can be recovered. One condition: both training and live scoring must use the value in force on the scoring date. Joining to the latest row would bring in information from after 1 June.

account_health_rating: no, not as stored.
It has the best score (0.868), but that score can't be trusted. It was tested with today's value, and for 9 of the 12 sampled customers that value was last changed between 13 June and 20 August 2025, inside the period you are predicting. The rows were created before 1 June, but the rating in them was overwritten later. It may already reflect customers cancelling or preparing to; the log can't show whether it does. Either way, the model would not have had those values on 1 June.

Don't fix this by keeping only the customers whose rating wasn't changed, or by blanking the others. Whether a rating was updated may itself be linked to cancelling. Ask whether the warehouse keeps a change history for this field. If it does, rebuild the rating as of 1 June and retest; it may still be useful. If not, start saving dated copies now so you can test it later.

engagement_index: no.
The timing is fine: all 12 sampled values were written on 31 May. It just adds almost nothing: 0.741 to 0.742, far inside the 0.006 spread. Its 0.71 on its own looks good, but it is built from session activity, which the model probably already captures through logins_30d and active_days_30d. It isn't worth another feature to maintain.

Two checks before you ship the discount:
1. The write log covers only 12 customers. Run the same date check on the full table: does every customer have a discount value written by 1 June, and were any older rows edited after that date? One sampled row (C1188) was edited in place in April. That is harmless here, but it shows rows can be changed.
2. The 0.006 is the spread of the scores, not of the improvement. Compare the model with and without the discount on the same folds and confirm the gain shows up in most of them.

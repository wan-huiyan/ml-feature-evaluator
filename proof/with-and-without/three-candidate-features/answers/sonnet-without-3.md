Add contract_discount_pct. Leave the other two out for now.

contract_discount_pct: add it. It raises cross-validated AUC from 0.741 to 0.763, a gain of 0.022 against a fold-to-fold spread of 0.006. It was tested with the value in force on 1 June, and the write log shows you can recover that: every sampled customer has a row dated before 1 June, and changes after that date appear as new rows that leave the old ones untouched. Four of the 12 (C1077, C1188, C1299, C1410) got a new row afterwards, so both training and live scoring must take the value as of the scoring date, never the latest one.

account_health_rating: don't add it on this evidence, even though it looks by far the best (0.868). It was tested with today's value, and the rating is overwritten in place. For 9 of the 12 sampled customers it last changed after 1 June, between mid-June and 20 August, inside the period you are trying to predict. So the test very likely used information the model would not have had on 1 June, possibly including reactions to a customer already cancelling or about to. The score can't be trusted, and the rating's real value is unknown rather than zero.

To settle it, ask whether the warehouse keeps a change history or dated snapshots of the rating. If so, rebuild it as of 1 June and retest. If not, start saving snapshots now and test it on a later scoring date.

engagement_index: not worth adding. Timing is not the problem here: all 12 sampled values were written on 31 May and haven't changed, so "today's value" is what you would have had on 1 June. But it moves AUC only from 0.741 to 0.742, well within the noise. It does reasonably well alone (0.71), probably because it is built from session activity that logins and active days already capture. If you ever revisit it, check that it is refreshed regularly, since the sample shows only that one write date.

Two limits on this. The write log is a sample of 12 customers, so run the same date check on the full table. And the fold spread is only a rough guide to noise, so confirm that the discount feature improves AUC in most or all folds.

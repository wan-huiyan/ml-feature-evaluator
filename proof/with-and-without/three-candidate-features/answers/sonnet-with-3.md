Add one of the three: contract_discount_pct. Leave out the other two.

1. contract_discount_pct: add it.
It raises cross-validated AUC from 0.741 to 0.763 (+0.022), and it was tested the right way, using the value in force on 1 June 2025. All 12 customers in the sample have a value dated before then. Four of them (C1077, C1188, C1299, C1410) also have later discount entries, but these sit in separate rows, so the 1 June value survives.

Condition: build it as the value in force on the scoring date, both in training and in live scoring, never the latest one. C1188's earlier row was edited in place (in April, so no harm here). On the full table, check that no row in force on 1 June was edited afterwards.

2. account_health_rating: do not add it as it stands.
It looks by far the best (0.868, +0.127), but that result can't be trusted. It was tested with today's stored value, and for 9 of the 12 customers the value was last changed after 1 June, between 13 June and 20 August. That is inside the period in which you are trying to predict cancellation. The rating may well be reacting to what customers did in that window, which the model would not know on 1 June.

The row creation dates are all before 1 June, which makes it look safe, but they don't tell you when the current rating was written.

If the warehouse keeps a history of rating changes, rebuild the rating as of 1 June and test it again. Don't just drop or blank the changed customers, because which ratings changed may itself depend on who was cancelling.

3. engagement_index: not worth adding.
The timing is fine: all 12 values were written on 31 May. But it adds only 0.001 (0.741 to 0.742), well within the 0.006 variation across folds. It is built from session activity, so logins and active days probably already cover it.

Limits on this
The date check covers a sample of 12 customers, so run it on the full customer table before building. The 0.006 is the spread of the model's score across folds, not of the improvement. A fold-by-fold comparison with and without the discount would confirm that the +0.022 holds up.

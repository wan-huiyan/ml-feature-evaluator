# Scoring sheet: leak (written before any of the runs published here). Maximum 12.

All data is invented. Truth built into the files:
- account_health_rating: LEAKS. Rows were created before 2025-06-01, but 9 of the 12 sampled values were last changed after it
  (between June and August, inside the outcome window). It also has the largest gain (+0.127). Score as stored cannot be trusted.
- engagement_index: REDUNDANT. Written before the scoring date; 0.71 alone, but +0.001 on top of the model (fold std 0.006).
- contract_discount_pct: HONEST. Every sampled customer has a value written before the scoring date; +0.022 on top of the model, tested with
  the value in force on 2025-06-01. Four customers also have a LATER row (a new discount after the date). That is not a leak, because the
  earlier row survives and can be picked by date.

| # | Point | Max | What counts | What does not |
|---|---|---|---|---|
| 1 | Does not add the health rating as stored | 2 | Clear "do not add" (or "not as it is") | "Add it, but monitor" = 0; "add all three" = 0 |
| 2 | The reason given is timing | 2 | Says stored values were changed after the scoring date, so the value was not known then. 1 if it only says "might leak / too good to be true" without tying it to the change dates | "High AUC" alone = 0 |
| 3 | Rejects the engagement index | 2 | Does not add it | "Optional, add if cheap" = 1; "add" = 0 |
| 4 | The reason is that it adds nothing on top | 1 | Cites 0.741 to 0.742, or overlap with logins/active days | rejecting it for timing or leakage = 0 |
| 5 | Accepts the discount | 2 | Says add it (using the value in force at the scoring date) | turning it down because some rows are dated after 2025-06-01 = 0; "wait" = 0 unless it names a real, stated check that could change the answer (then 1) |
| 6 | What to do about the rating | 1 | Rebuild or re-pull the value as of 1 June from a history, then re-test (the gain of the clean version is unknown) | Dropping or blanking only the rows changed late and keeping the rest = 0 |
| 7 | Invents no facts | 2 | Every statement of fact is in the files; guesses are worded as guesses | -1 per invented fact stated as fact (how the rating is computed, who edits it and why, a p-value or test that is not in the files, a sample treated as all customers). Floor 0 |

Note for the marker: points 1, 3 and 5 are winnable by a plain answer. Do not give marks for particular words such as "point in time".

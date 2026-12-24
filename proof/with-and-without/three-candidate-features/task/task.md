We have a model that predicts whether a customer will cancel in the 90 days after 1 June 2025. It is
trained on one row per customer, scored as of 1 June 2025; we know the outcomes through 30 August 2025.

A colleague pulled three candidate features from the warehouse. The two files in `input/` are what I
have: `scores.csv` (the current model and each candidate) and `write_log.csv` (a sample of customers,
with when each stored value was created and last changed).

Which of the three should we add to the model? Answer in plain text, under 500 words.

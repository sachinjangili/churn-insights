# Interview walkthrough

Use this as a study guide, not a claim of past work experience. This project
was built with AI assistance; reproduce the training and understand every
decision before discussing it in an interview.

1. **Business objective:** target optional retention review in a three-month
   planning gap after nine months of observed usage. No prediction is a fact.
2. **Why not accuracy alone?** About 84% of the data is non-churn. A model
   predicting everyone stays has high accuracy but catches no churners.
3. **Why average precision?** It summarizes precision–recall performance
   across thresholds and is informative for rare positive events. The
   baseline AP equals the positive fraction in the evaluated split.
4. **How did you avoid leakage?** Fit only on training rows. Group identical
   feature patterns before splitting. Drop target, status, age variables and
   derived customer value. Select model and threshold on validation only.
   A random grouped split is not a temporal validation.
5. **Why Random Forest?** It beat the logistic baseline on validation AP.
   Its trees model nonlinear activity interactions; logistic regression is
   simpler and more interpretable. Random Forest scores aren't calibrated.
6. **Why F2?** False negatives are costly in a retention workflow; F2 weights
   recall more than precision. The 0.33 threshold caught 94 of 100 positive
   holdout rows with 45 false alarms.
7. **How do the API and dashboard work?** Strict Pydantic model validates
   payloads, pandas maps ordered columns into the trained scikit-learn model;
   FastAPI returns score, review flag and threshold. The browser uses fetch
   against same-origin JSON routes; Docker trains inside the image.
8. **What next?** Temporal validation, probability calibration, group fairness
   checks, monitoring, authentication, request limits and data governance.

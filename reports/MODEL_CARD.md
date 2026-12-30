# Model card

**Intended use:** a portfolio demonstration of prioritizing telecom accounts
for voluntary retention review. No customer decisions should be automated
with this historical model.

**Dataset:** [Iranian Churn](https://doi.org/10.24432/C5JW3Z), 3,150 anonymous
customer rows, 495 positive churn labels (15.71%). Nine months of activity
precede the month-12 churn label; the intervening three months are the planning
gap. Source and license are documented in [data/README.md](../data/README.md).
The CSV contains a charge-band value 10 even though the source description
states 0–9, so the input contract accepts observed values 0–10.

**Features:** nine numeric behavioral/plan fields. Age and age group are
excluded to avoid direct demographic use; status is excluded as a potentially
strong proxy for churn, and customer value as a derived metric with unclear
calculation. Excluding demographics does not demonstrate fairness.

**Validation:** stratified grouped partitions using exact feature-pattern
hashes keep identical input patterns together. Train 1,884; validation 640;
test 626. Standardization for the logistic model is fitted only on training.
Class weighting addresses imbalance. The candidate with highest validation
average precision is selected; threshold is tuned for validation F2. Test
results are reported only for the selected model and majority baseline.

**Holdout:** Random Forest; threshold 0.33; ROC AUC 0.9669; average precision
0.8401; recall 0.9400; precision 0.6763; F1 0.7866; accuracy 0.9185.
94 churners flagged, 6 missed, 45 false positives, 481 true negatives.
Majority baseline accuracy 0.8403, recall 0. Test average precision 0.1597.
See [metrics.json](metrics.json) for full measurements.

**Limitations:** one historical company, no timestamp-level records, no
external/temporal holdout, possible near-duplicates and latent confounding,
no subgroup fairness study, no prospective business validation. Risk scores
are not calibrated probabilities and no savings or causal effects are claimed.
Threshold choice emphasizes recall, creating extra review workload. Monitor
drift, calibrate on newer data, validate by time and company, and evaluate
retention cost before considering production use.

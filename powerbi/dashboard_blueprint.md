# Power BI Dashboard Blueprint

## Page 1 — Executive Readmission Overview

Cards:

- test encounters
- observed early-readmission rate
- flagged encounter rate
- ROC-AUC
- PR-AUC
- validation-selected threshold

Visible note:

> Historical 1999–2008 UCI holdout results. Not a prospectively validated clinical decision-support model.

## Page 2 — Risk Decile Prioritization

Charts:

- observed readmission rate by risk decile
- share of all test readmissions captured by decile
- mean predicted probability by decile

Decile 10 = highest predicted probability.

## Page 3 — Patient & Encounter Profile

Break down test outcomes / risk scores by:

- age band
- race
- gender
- time in hospital

Use descriptive wording.

## Page 4 — Prior Utilization Drivers

Analyze:

- prior inpatient visits
- prior emergency visits
- prior outpatient visits
- number of diagnoses
- medication count

by risk decile and observed outcome.

## Page 5 — Model Performance

Show:

- ROC-AUC
- PR-AUC
- precision
- recall
- F1
- F2
- specificity
- confusion matrix

Make clear that the threshold was selected on validation, not test data.

## Page 6 — Subgroup Audit

Show descriptive performance for:

- age
- gender
- race

Mandatory note:

> This page audits model behavior. It is not a fairness certification and does not justify discriminatory use of protected characteristics.

## Page 7 — Methodology & Limitations

Show:

- UCI DOI
- historical period
- patient-group-aware split
- hospice/death exclusions
- target definition
- predictor exclusions
- model type
- external-validation limitation

# Methodology

## 1. Outcome definition

The UCI outcome has three values:

- `<30`
- `>30`
- `NO`

For this project:

```text
early_readmission = 1 if readmitted == "<30"
early_readmission = 0 otherwise
```

## 2. Cohort exclusions

Death/hospice-related discharge disposition IDs are excluded:

`11, 13, 14, 19, 20, 21`

Rows with `gender = Unknown/Invalid` are also excluded from modeling.

These exclusions are performed before splitting.

## 3. Diagnosis engineering

`diag_1`, `diag_2`, and `diag_3` are mapped to broad ICD-9 groupings.

The transformation is deterministic and does not use the readmission label.

## 4. Patient-group-aware splitting

The same `patient_nbr` is never allowed in more than one split.

First:

- 20% of patient groups are assigned to test.

Then the remaining patient groups are split so that approximately:

- 60% total encounters/patients are training;
- 20% validation;
- 20% test.

Exact encounter percentages can vary because patients have different numbers of encounters.

## 5. Preprocessing

Numeric features:

- median imputation;
- standardization.

Categorical features:

- most-frequent imputation;
- one-hot encoding;
- infrequent categories grouped by the encoder.

All preprocessing is fit using training data only.

## 6. Model

`LogisticRegression`

- L2 regularization;
- class-balanced loss;
- deterministic random seed;
- sparse one-hot feature matrix.

## 7. Threshold selection

Validation thresholds from 0.10 to 0.90 are evaluated.

For each threshold the pipeline calculates:

- precision;
- recall;
- F1;
- F2;
- specificity.

The threshold with the highest F2 is selected.

Ties favor the threshold closest to 0.50.

## 8. Final test evaluation

The frozen model and threshold are evaluated on the patient-disjoint test set.

Reported metrics:

- ROC-AUC;
- average precision / PR-AUC;
- Brier score;
- precision;
- recall;
- F1;
- F2;
- specificity;
- TP / FP / TN / FN.

## 9. Risk deciles

Test-set probabilities are ranked and divided into ten equal-frequency groups.

Decile 10 contains the highest predicted probabilities.

## 10. Subgroup audit

Test metrics are summarized for age, gender, and race when a subgroup has enough records.

This is descriptive model auditing.

It is not a fairness guarantee and does not establish clinical suitability.

# Data Dictionary

## Raw source

The original UCI fields are preserved in `data/raw/diabetic_data.csv`.

The target field:

| Field | Meaning |
|---|---|
| readmitted | `<30`, `>30`, or `NO` |

## Processed test predictions

| Field | Meaning |
|---|---|
| encounter_id | Original UCI encounter identifier |
| patient_group_hash | Short one-way hash of UCI patient_nbr used for split auditing |
| race | UCI race category |
| gender | UCI gender category |
| age | UCI age band |
| time_in_hospital | Length of stay in days |
| number_outpatient | Prior-year outpatient visits |
| number_emergency | Prior-year emergency visits |
| number_inpatient | Prior-year inpatient visits |
| early_readmission | Binary `<30` target |
| predicted_probability | Logistic model probability |
| predicted_flag | Classification using validation-selected threshold |
| risk_decile | 1–10; 10 is highest model probability |

## Model metrics

`model_metrics.csv` contains one row per metric:

- roc_auc
- pr_auc
- brier_score
- precision
- recall
- f1
- f2
- specificity
- true_positive
- false_positive
- true_negative
- false_negative
- selected_threshold
- test_prevalence

## Feature coefficients

`feature_coefficients.csv` contains:

- encoded feature name;
- logistic coefficient;
- absolute coefficient;
- direction.

Coefficients are associations in the fitted model, not causal effects.

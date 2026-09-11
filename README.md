# Hospital 30-Day Readmission Risk Analytics

A reproducible **UCI + Python + scikit-learn + SQL + Power BI** flagship portfolio project for retrospective analysis of early hospital readmission among inpatient encounters involving patients with diabetes.

> **Clinical-use warning:** This is a historical portfolio model trained on de-identified data from 1999–2008. It is **not a prospectively validated clinical decision-support system**, must not be used for individual care decisions, and does not establish that any feature causes readmission.

## Why This Repository Was Rebuilt

The previous repository was a generic analytics/ML skeleton. It referenced the UCI diabetic readmission dataset but contained no real data, no leakage-aware patient split, no reproducible model evaluation, and no usable Power BI analytical layer.

This rebuild uses the official UCI dataset:

**Diabetes 130-US Hospitals for Years 1999–2008**

UCI reports:

- 101,766 hospital encounters;
- 130 US hospitals and integrated delivery networks;
- data collected over 1999–2008;
- a readmission outcome with `<30`, `>30`, and `NO`;
- the analytical goal of identifying early readmission within 30 days.

Dataset DOI:

```text
10.24432/C5230J
```

License:

```text
CC BY 4.0
```

## Target

The binary portfolio target is:

```text
early_readmission = 1 when readmitted == "<30"
early_readmission = 0 when readmitted is ">30" or "NO"
```

This predicts **early readmission recorded in this historical dataset**, not a future patient's true clinical risk.

## Cohort Rules

Encounters with discharge disposition IDs:

```text
11, 13, 14, 19, 20, 21
```

are excluded because the UCI mapping corresponds to death/hospice-related dispositions where readmission is not a meaningful downstream outcome.

Rows with `gender = Unknown/Invalid` are also excluded from modeling.

No synthetic patient records are created.

## Leakage Prevention

A major improvement in this rebuild is the split strategy.

The UCI data contain repeated encounters for some patients. A random encounter-level split can place one patient's encounters in both training and test data.

This project instead uses **patient-group-aware splitting**:

```text
patient_nbr → one split only
```

The approximate split is:

- 60% training;
- 20% validation;
- 20% test.

The validation set is used to choose a decision threshold. The test set remains untouched until final evaluation.

`patient_nbr`, `encounter_id`, `readmitted`, and `discharge_disposition_id` are not used as model predictors.

## Features

The model combines:

### Utilization and encounter variables

- time in hospital;
- laboratory procedure count;
- procedure count;
- medication count;
- outpatient visits;
- emergency visits;
- prior inpatient visits;
- diagnosis count.

### Demographic / administrative variables

- race;
- gender;
- age band;
- admission type;
- admission source;
- medical specialty.

### Laboratory / diabetes-care variables

- maximum glucose result;
- HbA1c result;
- selected diabetes medication states;
- medication change indicator;
- diabetes medication indicator.

### Diagnosis engineering

The three ICD-9 diagnosis fields are converted into broad clinical groupings such as:

- Diabetes
- Circulatory
- Respiratory
- Digestive
- Genitourinary
- Musculoskeletal
- Neoplasm
- Injury
- Other / Missing

This reduces hundreds of sparse diagnosis codes into interpretable categories.

## Model

The primary model is regularized logistic regression with:

- median imputation for numeric features;
- most-frequent imputation for categorical features;
- numeric standardization;
- one-hot encoding;
- class-balanced logistic loss;
- deterministic random seed.

Logistic regression is used because it provides a reproducible and interpretable baseline suitable for a portfolio project.

## Validation Threshold

The model generates probabilities.

On the validation set, thresholds from 0.10 to 0.90 are evaluated and the threshold with the best **F2 score** is selected. F2 weights recall more heavily than precision, reflecting a screening-oriented use case.

The chosen threshold is then frozen before the test set is evaluated.

## Test Metrics

The repository reports:

- ROC-AUC;
- PR-AUC;
- precision;
- recall;
- F1;
- F2;
- specificity;
- Brier score;
- confusion-matrix counts.

These are retrospective holdout metrics from this dataset only.

They are **not evidence of prospective clinical effectiveness**.

## Risk Deciles

Test encounters are ranked by predicted probability and divided into ten risk deciles.

For each decile the project reports:

- encounter count;
- observed early-readmission count;
- observed early-readmission rate;
- mean predicted probability;
- share of all test readmissions captured.

This is useful for discussing operational prioritization without claiming a clinically approved cutoff.

## Subgroup Audit

The project reports descriptive test-set performance by:

- age band;
- gender;
- race.

This is an **audit of model behavior**, not a fairness certification and not a recommendation to use protected attributes for discriminatory decision-making.

## Outputs

```text
data/raw/
  diabetic_data.csv
  IDS_mapping.csv
  source_metadata.json

data/processed/
  test_predictions.csv
  split_membership.csv
  model_metrics.csv
  threshold_analysis.csv
  feature_coefficients.csv
  risk_deciles.csv
  subgroup_performance.csv
  cohort_summary.csv
  model_metadata.json
  hospital_readmission.sqlite

data/powerbi/
  test_predictions.csv
  model_metrics.csv
  risk_deciles.csv
  subgroup_performance.csv
  feature_coefficients.csv
  cohort_summary.csv
```

## Pipeline

```text
Official UCI archive
        ↓
src/01_extract_uci.py
        ↓
data/raw/
        ↓
src/02_build_readmission_model.py
        ↓
data/processed/
        ↓
src/03_build_sqlite.py
        ↓
hospital_readmission.sqlite
        ↓
src/04_export_powerbi.py
        ↓
data/powerbi/
```

## Run

```bash
python -m pip install -r requirements.txt
python src/01_extract_uci.py
python src/02_build_readmission_model.py
python src/03_build_sqlite.py
python src/04_export_powerbi.py
python src/validate_repo.py
```

GitHub Actions intentionally does **not** call the live UCI endpoint. CI rebuilds the model and downstream analytics from the committed UCI CSV.

## Power BI Pages

1. Executive Readmission Overview
2. Risk Decile Prioritization
3. Patient & Encounter Profile
4. Prior Utilization Drivers
5. Model Performance
6. Subgroup Audit
7. Methodology & Limitations

## Interview Summary

> I rebuilt a generic hospital-readmission repository into a reproducible machine-learning workflow using the UCI Diabetes 130-US Hospitals dataset. I define early readmission as a return within 30 days, remove death/hospice discharge encounters, prevent patient leakage by splitting on patient identifiers rather than encounters, engineer interpretable diagnosis groups, train a regularized class-balanced logistic model, tune the operating threshold only on validation data, evaluate once on a patient-disjoint test set, create risk-decile analytics and subgroup performance audits, and publish SQLite and Power BI-ready outputs with data provenance and CI validation.

## Skills Demonstrated

- healthcare machine learning
- patient-group-aware model validation
- leakage prevention
- logistic regression
- class imbalance handling
- ROC-AUC / PR-AUC
- threshold optimization
- risk stratification
- diagnosis feature engineering
- explainable coefficients
- subgroup performance audit
- pandas / scikit-learn
- SQLite / SQL
- Power BI modeling
- reproducible data provenance
- GitHub Actions CI

## Author

**Abhijeet Vasantrao Patil**  
GitHub: https://github.com/abhijeet9066-hub

# Limitations

- The dataset is historical (1999–2008).
- It represents encounters involving patients with diabetes, not all hospital admissions.
- The dataset is de-identified but contains demographic attributes such as age, gender, and race.
- Repeated encounters exist; this project addresses leakage by grouping splits on patient_nbr.
- The binary target combines `>30` and `NO` into the negative class because the portfolio objective is early readmission within 30 days.
- Death/hospice-related discharge dispositions are excluded because these encounters are not meaningful candidates for readmission.
- Missing values and `?` markers are handled through the documented preprocessing pipeline.
- One-hot logistic regression is an interpretable baseline and may not capture complex nonlinear relationships.
- Class weighting changes the training objective and predicted probabilities should not be assumed to be perfectly calibrated.
- Risk deciles are retrospective ranking tools, not clinical triage categories.
- Subgroup performance summaries do not constitute a fairness certification.
- Model coefficients describe statistical associations, not causation.
- No prospective external validation has been performed.
- The project is not intended for individual patient care or automated clinical decision-making.

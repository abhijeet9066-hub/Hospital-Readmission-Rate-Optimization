-- Hospital 30-Day Readmission Risk Analytics

-- 1. Test-set readmission rate and model operating point
SELECT
    COUNT(*) AS test_encounters,
    SUM(early_readmission) AS observed_early_readmissions,
    ROUND(100.0 * AVG(early_readmission), 2) AS observed_readmission_pct,
    SUM(predicted_flag) AS flagged_encounters,
    ROUND(100.0 * AVG(predicted_flag), 2) AS flagged_pct
FROM test_predictions;

-- 2. Risk-decile lift table
SELECT
    risk_decile,
    encounters,
    observed_early_readmissions,
    ROUND(100.0 * observed_readmission_rate, 2) AS observed_readmission_pct,
    ROUND(mean_predicted_probability, 4) AS mean_predicted_probability,
    ROUND(100.0 * share_of_test_readmissions, 2) AS share_of_test_readmissions_pct
FROM risk_deciles
ORDER BY risk_decile DESC;

-- 3. Prior utilization profile by risk decile
SELECT
    risk_decile,
    COUNT(*) AS encounters,
    ROUND(AVG(number_inpatient), 2) AS avg_prior_inpatient,
    ROUND(AVG(number_emergency), 2) AS avg_prior_emergency,
    ROUND(AVG(number_outpatient), 2) AS avg_prior_outpatient,
    ROUND(AVG(time_in_hospital), 2) AS avg_length_of_stay
FROM test_predictions
GROUP BY risk_decile
ORDER BY risk_decile DESC;

-- 4. Subgroup audit
SELECT
    subgroup_dimension,
    subgroup_value,
    n,
    ROUND(100.0 * observed_prevalence, 2) AS observed_prevalence_pct,
    ROUND(roc_auc, 4) AS roc_auc,
    ROUND(pr_auc, 4) AS pr_auc,
    ROUND(precision, 4) AS precision,
    ROUND(recall, 4) AS recall
FROM subgroup_performance
ORDER BY subgroup_dimension, n DESC;

-- 5. Strongest absolute logistic coefficients
SELECT
    feature,
    ROUND(coefficient, 4) AS coefficient,
    direction
FROM feature_coefficients
ORDER BY absolute_coefficient DESC
LIMIT 30;

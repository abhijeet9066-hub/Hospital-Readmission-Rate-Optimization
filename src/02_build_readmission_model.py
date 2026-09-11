from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config" / "config.json").read_text(encoding="utf-8"))
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

SOURCE = RAW / "diabetic_data.csv"
RANDOM_STATE = int(CONFIG["random_state"])
NUMERIC = CONFIG["numeric_features"]
CATEGORICAL = CONFIG["categorical_features"]
EXCLUDED_DISPOSITIONS = set(int(x) for x in CONFIG["excluded_discharge_disposition_ids"])


def diagnosis_group(value):
    if pd.isna(value):
        return "Missing"
    text = str(value).strip()
    if not text or text == "?":
        return "Missing"
    if text.startswith(("V", "E")):
        return "Other"
    try:
        code = float(text)
    except ValueError:
        return "Other"

    if 250 <= code < 251:
        return "Diabetes"
    if 390 <= code <= 459 or 785 <= code < 786:
        return "Circulatory"
    if 460 <= code <= 519 or 786 <= code < 787:
        return "Respiratory"
    if 520 <= code <= 579 or 787 <= code < 788:
        return "Digestive"
    if 580 <= code <= 629 or 788 <= code < 789:
        return "Genitourinary"
    if 710 <= code <= 739:
        return "Musculoskeletal"
    if 140 <= code <= 239:
        return "Neoplasm"
    if 800 <= code <= 999:
        return "Injury"
    return "Other"


def patient_hash(value) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]


def safe_div(a, b):
    return float(a / b) if b else 0.0


def classification_at_threshold(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, pred, beta=2, zero_division=0)),
        "specificity": safe_div(tn, tn + fp),
        "true_positive": int(tp),
        "false_positive": int(fp),
        "true_negative": int(tn),
        "false_negative": int(fn),
    }


def subgroup_rows(test_df, group_col, threshold):
    rows = []
    for value, g in test_df.groupby(group_col, dropna=False):
        if len(g) < 100:
            continue
        y = g["early_readmission"].to_numpy(dtype=int)
        p = g["predicted_probability"].to_numpy(dtype=float)
        pred = (p >= threshold).astype(int)

        auc = np.nan
        pr_auc = np.nan
        if len(np.unique(y)) == 2:
            auc = roc_auc_score(y, p)
            pr_auc = average_precision_score(y, p)

        rows.append({
            "subgroup_dimension": group_col,
            "subgroup_value": "Missing" if pd.isna(value) else str(value),
            "n": int(len(g)),
            "observed_prevalence": float(y.mean()),
            "mean_predicted_probability": float(p.mean()),
            "predicted_positive_rate": float(pred.mean()),
            "roc_auc": float(auc) if not pd.isna(auc) else np.nan,
            "pr_auc": float(pr_auc) if not pd.isna(pr_auc) else np.nan,
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
        })
    return rows


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError("Run src/01_extract_uci.py first.")

    raw = pd.read_csv(SOURCE, na_values=["?"], low_memory=False)
    raw_rows = len(raw)

    required = set(NUMERIC) | {
        "encounter_id", "patient_nbr", "race", "gender", "age",
        "admission_type_id", "admission_source_id", "medical_specialty",
        "discharge_disposition_id", "diag_1", "diag_2", "diag_3",
        "max_glu_serum", "A1Cresult", "metformin", "glimepiride",
        "glipizide", "glyburide", "pioglitazone", "rosiglitazone",
        "insulin", "change", "diabetesMed", "readmitted"
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise RuntimeError(f"Missing expected source columns: {missing}")

    raw["discharge_disposition_id"] = pd.to_numeric(
        raw["discharge_disposition_id"], errors="coerce"
    )

    cohort = raw.loc[
        ~raw["discharge_disposition_id"].isin(EXCLUDED_DISPOSITIONS)
    ].copy()

    cohort = cohort.loc[
        cohort["gender"].fillna("Missing").astype(str) != "Unknown/Invalid"
    ].copy()

    cohort["early_readmission"] = (cohort["readmitted"] == "<30").astype(int)

    for col in ["diag_1", "diag_2", "diag_3"]:
        cohort[f"{col}_group"] = cohort[col].map(diagnosis_group)

    # Administrative identifiers are categories, not continuous quantities.
    for col in ["admission_type_id", "admission_source_id"]:
        cohort[col] = cohort[col].astype("Int64").astype("string")

    feature_cols = NUMERIC + CATEGORICAL
    X = cohort[feature_cols].copy()
    y = cohort["early_readmission"].to_numpy(dtype=int)
    groups = cohort["patient_nbr"].astype(str).to_numpy()

    # Patient-disjoint test split.
    outer = GroupShuffleSplit(
        n_splits=1,
        test_size=float(CONFIG["test_size"]),
        random_state=RANDOM_STATE,
    )
    trainval_idx, test_idx = next(outer.split(X, y, groups=groups))

    X_trainval = X.iloc[trainval_idx]
    y_trainval = y[trainval_idx]
    groups_trainval = groups[trainval_idx]

    # Patient-disjoint train/validation split inside training pool.
    inner = GroupShuffleSplit(
        n_splits=1,
        test_size=float(CONFIG["validation_fraction_of_trainval"]),
        random_state=RANDOM_STATE + 1,
    )
    train_rel, val_rel = next(
        inner.split(X_trainval, y_trainval, groups=groups_trainval)
    )

    train_idx = trainval_idx[train_rel]
    val_idx = trainval_idx[val_rel]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=25,
                sparse_output=True,
            ),
        ),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", categorical_pipe, CATEGORICAL),
    ])

    classifier = LogisticRegression(
        penalty="l2",
        C=1.0,
        class_weight="balanced",
        solver="saga",
        max_iter=800,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("model", classifier),
    ])

    print("Training class-balanced logistic regression...")
    pipe.fit(X.iloc[train_idx], y[train_idx])

    val_prob = pipe.predict_proba(X.iloc[val_idx])[:, 1]

    threshold_rows = []
    for threshold in np.round(np.arange(0.10, 0.901, 0.01), 2):
        threshold_rows.append(
            classification_at_threshold(y[val_idx], val_prob, threshold)
        )
    threshold_df = pd.DataFrame(threshold_rows)
    threshold_df["distance_from_half"] = (threshold_df["threshold"] - 0.50).abs()
    chosen_row = threshold_df.sort_values(
        ["f2", "distance_from_half", "threshold"],
        ascending=[False, True, True],
        kind="stable",
    ).iloc[0]
    chosen_threshold = float(chosen_row["threshold"])
    threshold_df["selected"] = (
        threshold_df["threshold"] == chosen_threshold
    ).astype(int)
    threshold_df.drop(columns=["distance_from_half"]).to_csv(
        PROCESSED / "threshold_analysis.csv",
        index=False,
    )

    test_prob = pipe.predict_proba(X.iloc[test_idx])[:, 1]
    test_y = y[test_idx]
    threshold_metrics = classification_at_threshold(
        test_y, test_prob, chosen_threshold
    )

    test_metrics = {
        "roc_auc": float(roc_auc_score(test_y, test_prob)),
        "pr_auc": float(average_precision_score(test_y, test_prob)),
        "brier_score": float(brier_score_loss(test_y, test_prob)),
        "precision": threshold_metrics["precision"],
        "recall": threshold_metrics["recall"],
        "f1": threshold_metrics["f1"],
        "f2": threshold_metrics["f2"],
        "specificity": threshold_metrics["specificity"],
        "true_positive": threshold_metrics["true_positive"],
        "false_positive": threshold_metrics["false_positive"],
        "true_negative": threshold_metrics["true_negative"],
        "false_negative": threshold_metrics["false_negative"],
        "selected_threshold": chosen_threshold,
        "test_prevalence": float(test_y.mean()),
    }
    pd.DataFrame(
        [{"metric": k, "value": v} for k, v in test_metrics.items()]
    ).to_csv(PROCESSED / "model_metrics.csv", index=False)

    # Predictions for the held-out patient-disjoint test set.
    source_test = cohort.iloc[test_idx].copy()
    pred_df = pd.DataFrame({
        "encounter_id": source_test["encounter_id"].astype(str).to_numpy(),
        "patient_group_hash": source_test["patient_nbr"].map(patient_hash).to_numpy(),
        "race": source_test["race"].fillna("Missing").astype(str).to_numpy(),
        "gender": source_test["gender"].fillna("Missing").astype(str).to_numpy(),
        "age": source_test["age"].fillna("Missing").astype(str).to_numpy(),
        "time_in_hospital": source_test["time_in_hospital"].to_numpy(),
        "number_outpatient": source_test["number_outpatient"].to_numpy(),
        "number_emergency": source_test["number_emergency"].to_numpy(),
        "number_inpatient": source_test["number_inpatient"].to_numpy(),
        "early_readmission": test_y,
        "predicted_probability": test_prob,
        "predicted_flag": (test_prob >= chosen_threshold).astype(int),
    })
    pred_df["risk_decile"] = (
        pd.qcut(
            pred_df["predicted_probability"].rank(method="first"),
            10,
            labels=False,
        )
        + 1
    ).astype(int)
    pred_df.to_csv(PROCESSED / "test_predictions.csv", index=False)

    # Patient split audit with hashed patient group only.
    split_labels = np.empty(len(cohort), dtype=object)
    split_labels[train_idx] = "train"
    split_labels[val_idx] = "validation"
    split_labels[test_idx] = "test"

    membership = pd.DataFrame({
        "patient_group_hash": cohort["patient_nbr"].map(patient_hash),
        "split": split_labels,
    }).drop_duplicates()

    # Any duplicated hash in different splits would indicate group leakage.
    if membership.groupby("patient_group_hash")["split"].nunique().max() != 1:
        raise RuntimeError("Patient-group leakage detected across splits.")

    membership.to_csv(PROCESSED / "split_membership.csv", index=False)

    # Risk deciles: decile 10 is highest predicted risk.
    total_positive = int(pred_df["early_readmission"].sum())
    decile_rows = []
    for decile, g in pred_df.groupby("risk_decile", sort=True):
        observed = int(g["early_readmission"].sum())
        decile_rows.append({
            "risk_decile": int(decile),
            "encounters": int(len(g)),
            "observed_early_readmissions": observed,
            "observed_readmission_rate": float(g["early_readmission"].mean()),
            "mean_predicted_probability": float(g["predicted_probability"].mean()),
            "share_of_test_readmissions": safe_div(observed, total_positive),
        })
    pd.DataFrame(decile_rows).to_csv(
        PROCESSED / "risk_deciles.csv", index=False
    )

    # Coefficients.
    feature_names = pipe.named_steps["preprocess"].get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_[0]
    coeff_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefs,
        "absolute_coefficient": np.abs(coefs),
        "direction": np.where(coefs >= 0, "higher_model_score", "lower_model_score"),
    }).sort_values("absolute_coefficient", ascending=False)
    coeff_df.to_csv(PROCESSED / "feature_coefficients.csv", index=False)

    # Subgroup audit on untouched test set.
    subgroup = []
    for col in ["age", "gender", "race"]:
        subgroup.extend(subgroup_rows(pred_df, col, chosen_threshold))
    pd.DataFrame(subgroup).to_csv(
        PROCESSED / "subgroup_performance.csv", index=False
    )

    excluded_disposition_rows = int(
        raw["discharge_disposition_id"].isin(EXCLUDED_DISPOSITIONS).sum()
    )
    cohort_summary = pd.DataFrame([
        {"metric": "raw_encounters", "value": raw_rows},
        {"metric": "excluded_death_hospice_encounters", "value": excluded_disposition_rows},
        {"metric": "modeling_encounters", "value": len(cohort)},
        {"metric": "unique_modeling_patients", "value": cohort["patient_nbr"].nunique()},
        {"metric": "early_readmission_encounters", "value": int(cohort["early_readmission"].sum())},
        {"metric": "early_readmission_prevalence", "value": float(cohort["early_readmission"].mean())},
        {"metric": "train_encounters", "value": len(train_idx)},
        {"metric": "validation_encounters", "value": len(val_idx)},
        {"metric": "test_encounters", "value": len(test_idx)},
        {"metric": "train_patients", "value": len(set(groups[train_idx]))},
        {"metric": "validation_patients", "value": len(set(groups[val_idx]))},
        {"metric": "test_patients", "value": len(set(groups[test_idx]))},
    ])
    cohort_summary.to_csv(PROCESSED / "cohort_summary.csv", index=False)

    metadata = {
        "algorithm": "LogisticRegression",
        "target": "readmitted == '<30'",
        "random_state": RANDOM_STATE,
        "patient_group_aware_split": True,
        "excluded_discharge_disposition_ids": sorted(EXCLUDED_DISPOSITIONS),
        "raw_rows": raw_rows,
        "modeling_rows": len(cohort),
        "unique_patients": int(cohort["patient_nbr"].nunique()),
        "train_rows": int(len(train_idx)),
        "validation_rows": int(len(val_idx)),
        "test_rows": int(len(test_idx)),
        "train_patients": int(len(set(groups[train_idx]))),
        "validation_patients": int(len(set(groups[val_idx]))),
        "test_patients": int(len(set(groups[test_idx]))),
        "selected_threshold": chosen_threshold,
        "test_metrics": test_metrics,
        "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL,
        "non_predictor_fields": [
            "encounter_id",
            "patient_nbr",
            "readmitted",
            "discharge_disposition_id",
        ],
    }
    (PROCESSED / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Raw rows: {raw_rows:,}")
    print(f"Modeling cohort rows: {len(cohort):,}")
    print(f"Unique patients: {cohort['patient_nbr'].nunique():,}")
    print(
        f"Split rows — train: {len(train_idx):,}, "
        f"validation: {len(val_idx):,}, test: {len(test_idx):,}"
    )
    print(f"Selected threshold: {chosen_threshold:.2f}")
    print(f"Test ROC-AUC: {test_metrics['roc_auc']:.4f}")
    print(f"Test PR-AUC: {test_metrics['pr_auc']:.4f}")
    print(f"Test recall: {test_metrics['recall']:.4f}")
    print(f"Test precision: {test_metrics['precision']:.4f}")


if __name__ == "__main__":
    main()

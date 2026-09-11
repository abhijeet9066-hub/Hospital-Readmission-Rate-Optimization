from pathlib import Path
import json
import re
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

required = [
    ROOT / "README.md",
    ROOT / "config" / "config.json",
    RAW / "diabetic_data.csv",
    RAW / "IDS_mapping.csv",
    RAW / "source_metadata.json",
    ROOT / "data" / "source_manifest.csv",
    PROCESSED / "test_predictions.csv",
    PROCESSED / "split_membership.csv",
    PROCESSED / "model_metrics.csv",
    PROCESSED / "threshold_analysis.csv",
    PROCESSED / "feature_coefficients.csv",
    PROCESSED / "risk_deciles.csv",
    PROCESSED / "subgroup_performance.csv",
    PROCESSED / "cohort_summary.csv",
    PROCESSED / "model_metadata.json",
    PROCESSED / "hospital_readmission.sqlite",
    ROOT / "data" / "powerbi" / "test_predictions.csv",
    ROOT / "docs" / "data_provenance.md",
    ROOT / "docs" / "methodology.md",
    ROOT / "docs" / "data_dictionary.md",
    ROOT / "docs" / "limitations.md",
    ROOT / "sql" / "analysis_queries.sql",
    ROOT / "powerbi" / "dashboard_blueprint.md",
    ROOT / "powerbi" / "measures.dax",
    ROOT / ".github" / "workflows" / "ci.yml",
]
missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
if missing:
    raise SystemExit("Missing required files: " + ", ".join(missing))

for legacy in [
    ROOT / "config" / "config.yaml",
    ROOT / "src" / "01_ingest.py",
    ROOT / "src" / "02_clean.py",
    ROOT / "src" / "03_train_model.py",
]:
    if legacy.exists():
        raise SystemExit(f"Legacy placeholder file remains: {legacy.relative_to(ROOT)}")

source_meta = json.loads((RAW / "source_metadata.json").read_text(encoding="utf-8"))
if source_meta.get("raw_row_count") != 101766:
    raise SystemExit(f"Unexpected raw row count: {source_meta.get('raw_row_count')}")
if source_meta.get("source_doi") != "10.24432/C5230J":
    raise SystemExit("Unexpected UCI source DOI.")
if source_meta.get("synthetic_data") is not False:
    raise SystemExit("Source metadata must identify data as non-synthetic.")
if not re.fullmatch(r"[0-9a-f]{64}", source_meta.get("archive_sha256", "")):
    raise SystemExit("Missing or invalid archive SHA-256.")

pred = pd.read_csv(PROCESSED / "test_predictions.csv")
membership = pd.read_csv(PROCESSED / "split_membership.csv")
metrics = pd.read_csv(PROCESSED / "model_metrics.csv")
thresholds = pd.read_csv(PROCESSED / "threshold_analysis.csv")
coefs = pd.read_csv(PROCESSED / "feature_coefficients.csv")
deciles = pd.read_csv(PROCESSED / "risk_deciles.csv")
subgroups = pd.read_csv(PROCESSED / "subgroup_performance.csv")
cohort = pd.read_csv(PROCESSED / "cohort_summary.csv")
model_meta = json.loads((PROCESSED / "model_metadata.json").read_text(encoding="utf-8"))

if len(pred) < 10000:
    raise SystemExit(f"Test prediction table unexpectedly small: {len(pred)}")
if pred["encounter_id"].nunique() != len(pred):
    raise SystemExit("Test encounter_id must be unique.")
if pred["predicted_probability"].lt(0).any() or pred["predicted_probability"].gt(1).any():
    raise SystemExit("Predicted probabilities outside [0,1].")
if set(pred["predicted_flag"].dropna().unique()) - {0, 1}:
    raise SystemExit("predicted_flag must be binary.")
if sorted(deciles["risk_decile"].astype(int).unique().tolist()) != list(range(1, 11)):
    raise SystemExit("Expected exactly risk deciles 1 through 10.")

patient_split_counts = membership.groupby("patient_group_hash")["split"].nunique()
if patient_split_counts.max() != 1:
    raise SystemExit("Patient-group leakage detected across train/validation/test.")

if thresholds["selected"].sum() != 1:
    raise SystemExit("Exactly one validation threshold must be selected.")

metric_map = dict(zip(metrics["metric"], metrics["value"]))
for name in ["roc_auc", "pr_auc", "precision", "recall", "f1", "f2", "specificity", "selected_threshold"]:
    if name not in metric_map:
        raise SystemExit(f"Missing test metric: {name}")
    value = float(metric_map[name])
    if not (0 <= value <= 1):
        raise SystemExit(f"Metric outside [0,1]: {name}={value}")

if float(metric_map["roc_auc"]) <= 0.5:
    raise SystemExit("ROC-AUC is not above chance; inspect pipeline/data.")
if len(coefs) < 20:
    raise SystemExit("Feature coefficient table unexpectedly small.")
if len(subgroups) < 5:
    raise SystemExit("Subgroup audit unexpectedly small.")

if model_meta.get("patient_group_aware_split") is not True:
    raise SystemExit("Model metadata does not confirm patient-group-aware split.")
if "patient_nbr" not in model_meta.get("non_predictor_fields", []):
    raise SystemExit("patient_nbr must be recorded as a non-predictor.")
if "readmitted" not in model_meta.get("non_predictor_fields", []):
    raise SystemExit("readmitted must be recorded as a non-predictor.")

conn = sqlite3.connect(PROCESSED / "hospital_readmission.sqlite")
try:
    db_pred = conn.execute("SELECT COUNT(*) FROM test_predictions").fetchone()[0]
    db_metrics = conn.execute("SELECT COUNT(*) FROM model_metrics").fetchone()[0]
    db_deciles = conn.execute("SELECT COUNT(*) FROM risk_deciles").fetchone()[0]
finally:
    conn.close()

if (db_pred, db_metrics, db_deciles) != (len(pred), len(metrics), len(deciles)):
    raise SystemExit("SQLite row counts do not match processed outputs.")

readme = (ROOT / "README.md").read_text(encoding="utf-8")
normalized = readme.replace("**", "").replace("`", "").lower()
required_phrases = [
    "patient-group-aware splitting",
    "not a prospectively validated clinical decision-support system",
    "not evidence of prospective clinical effectiveness",
    "audit of model behavior",
]
for phrase in required_phrases:
    if phrase not in normalized:
        raise SystemExit(f"Required interpretation statement missing: {phrase}")

print("PASS: official UCI source and SHA-256 provenance captured")
print(f"PASS: raw UCI encounters = {source_meta['raw_row_count']:,}")
print(f"PASS: patient-disjoint test prediction rows = {len(pred):,}")
print("PASS: patient hashes belong to exactly one split")
print(f"PASS: selected validation threshold = {float(metric_map['selected_threshold']):.2f}")
print(f"PASS: test ROC-AUC = {float(metric_map['roc_auc']):.4f}")
print(f"PASS: test PR-AUC = {float(metric_map['pr_auc']):.4f}")
print("PASS: risk deciles 1–10 generated")
print("PASS: SQLite warehouse matches processed outputs")
print("PASS: clinical-use, prospective-validation and subgroup-audit limitations documented")

from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
DB = PROCESSED / "hospital_readmission.sqlite"

TABLES = {
    "test_predictions": "test_predictions.csv",
    "model_metrics": "model_metrics.csv",
    "threshold_analysis": "threshold_analysis.csv",
    "feature_coefficients": "feature_coefficients.csv",
    "risk_deciles": "risk_deciles.csv",
    "subgroup_performance": "subgroup_performance.csv",
    "cohort_summary": "cohort_summary.csv",
}


def main() -> None:
    for filename in TABLES.values():
        path = PROCESSED / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run src/02_build_readmission_model.py first.")

    conn = sqlite3.connect(DB)
    try:
        counts = {}
        for table, filename in TABLES.items():
            df = pd.read_csv(PROCESSED / filename)
            df.to_sql(table, conn, if_exists="replace", index=False)
            counts[table] = len(df)

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_test_decile "
            "ON test_predictions(risk_decile)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_test_outcome "
            "ON test_predictions(early_readmission)"
        )
        conn.commit()
    finally:
        conn.close()

    print(f"SQLite database: {DB}")
    for table, count in counts.items():
        print(f"{table} rows: {count:,}")


if __name__ == "__main__":
    main()

from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
POWERBI = ROOT / "data" / "powerbi"
POWERBI.mkdir(parents=True, exist_ok=True)

FILES = [
    "test_predictions.csv",
    "model_metrics.csv",
    "risk_deciles.csv",
    "subgroup_performance.csv",
    "feature_coefficients.csv",
    "cohort_summary.csv",
]


def main() -> None:
    for name in FILES:
        src = PROCESSED / name
        dst = POWERBI / name
        if not src.exists():
            raise FileNotFoundError(f"Missing {src}. Run prior pipeline steps first.")
        shutil.copy2(src, dst)
        print(f"Exported {dst}")


if __name__ == "__main__":
    main()

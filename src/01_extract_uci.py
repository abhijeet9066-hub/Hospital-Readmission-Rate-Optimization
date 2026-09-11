from __future__ import annotations

from pathlib import Path
from urllib.request import Request, urlopen
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config" / "config.json").read_text(encoding="utf-8"))
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

URL = CONFIG["source_url"]
EXPECTED_ROWS = int(CONFIG["expected_raw_rows"])
EXPECTED_FILES = ["diabetic_data.csv", "IDS_mapping.csv"]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    print("Downloading official UCI diabetes hospital archive...")
    req = Request(
        URL,
        headers={
            "User-Agent": "hospital-readmission-risk-analytics-portfolio/1.0",
            "Accept": "application/zip,*/*;q=0.8",
        },
    )
    with urlopen(req, timeout=180) as response:
        archive = response.read()

    if len(archive) < 100_000:
        raise RuntimeError("Downloaded UCI archive is unexpectedly small.")

    archive_sha = sha256_bytes(archive)

    extracted_meta = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        names = zf.namelist()
        for expected in EXPECTED_FILES:
            matches = [n for n in names if n.endswith(expected)]
            if len(matches) != 1:
                raise RuntimeError(
                    f"Expected exactly one {expected} in UCI archive; found {matches}"
                )
            data = zf.read(matches[0])
            out = RAW / expected
            out.write_bytes(data)
            extracted_meta[expected] = {
                "archive_member": matches[0],
                "bytes": len(data),
                "sha256": sha256_bytes(data),
            }

    diabetic_path = RAW / "diabetic_data.csv"
    with diabetic_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames or []

    if len(rows) != EXPECTED_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS} raw rows; found {len(rows)}.")

    required = {"encounter_id", "patient_nbr", "readmitted", "discharge_disposition_id"}
    missing = sorted(required - set(columns))
    if missing:
        raise RuntimeError(f"Missing expected UCI columns: {missing}")

    metadata = {
        "dataset": CONFIG["dataset_name"],
        "uci_dataset_id": CONFIG["uci_dataset_id"],
        "source_url": URL,
        "source_doi": CONFIG["source_doi"],
        "license": "CC BY 4.0",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_sha256": archive_sha,
        "archive_bytes": len(archive),
        "files": extracted_meta,
        "raw_row_count": len(rows),
        "raw_columns": columns,
        "synthetic_data": False,
    }
    (RAW / "source_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Raw encounter rows: {len(rows):,}")
    print(f"Archive SHA-256: {archive_sha}")
    for name in EXPECTED_FILES:
        print(f"Extracted: {RAW / name}")


if __name__ == "__main__":
    main()

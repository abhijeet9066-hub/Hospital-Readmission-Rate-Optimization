# Data Provenance

## Dataset

UCI Machine Learning Repository:

**Diabetes 130-US Hospitals for Years 1999-2008**

- UCI dataset ID: `296`
- DOI: `10.24432/C5230J`
- License: CC BY 4.0
- Reported instances: 101,766
- Historical period: 1999–2008
- Scope: 130 US hospitals and integrated delivery networks

## Files

The official archive contains:

- `diabetic_data.csv`
- `IDS_mapping.csv`

The extractor preserves both files in `data/raw/`.

## Download audit trail

`src/01_extract_uci.py` records:

- retrieval timestamp in UTC;
- exact UCI archive URL;
- archive SHA-256 checksum;
- archive byte size;
- extracted file names;
- individual file SHA-256 checksums;
- raw encounter row count;
- raw column names.

Metadata are written to:

`data/raw/source_metadata.json`

## No synthetic data

The project does not generate synthetic encounters, outcomes, demographics, or diagnoses.

All model training rows originate from the public UCI dataset.

## Historical limitation

The source reflects historical hospital encounters from 1999–2008.

It should not be treated as representative of current clinical practice, current hospital operations, or current patient populations.

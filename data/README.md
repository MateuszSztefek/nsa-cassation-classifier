# data/

Everything in this directory except this file is ignored by git.
Set `DATA_DIR` to point somewhere else if you keep data outside the repo.

```
data/
  raw/pl-nsa/   the JuDDGES/pl-nsa dataset as downloaded from Hugging Face, never edited
  interim/      derived from raw, reproducible with the package's commands
  processed/    frozen modelling datasets, shared with the team via Google Drive
```

## Files

| Path | Written by | One row is |
| --- | --- | --- |
| `raw/pl-nsa/data/data_<n>.parquet` (46 files, 31.3 GB) | `nsa-download` | one judgment or order published by an administrative court (WSA or NSA) |
| `raw/pl-nsa/README.md` | `nsa-download` | the dataset card at the pinned revision (not tabular) |
| `raw/pl-nsa/_meta.json` | `nsa-download` | dataset revision, download time and, per parquet file, size, SHA-256 and row count (not tabular) |
| `interim/pairs.parquet` | `nsa-pairs` | one NSA cassation judgment (OSK, FSK or GSK docket), with the WSA judgment it reviews if one was found, the outcome and a `status` saying whether the pair is usable |
| `processed/nsa-cassation-<hash>.parquet` | `nsa-dataset` | one WSA judgment whose cassation appeal NSA decided on the merits: the judgment's text and metadata (`wsa_*`), the NSA ruling (`nsa_*`), `label` and `split` |
| `processed/nsa-cassation-<hash>.json` | `nsa-dataset` | sidecar of the file above: SHA-256, source revision, record flow, splits, columns with fill rates (not tabular) |

`nsa-download` fetches the revision pinned as `HF_REVISION` in
`src/nsa_cassation/config.py`, checks every file against the SHA-256 published
by Hugging Face and can be re-run to resume. It refuses to start without enough
free disk space; `nsa-download --limit 1` fetches only the smallest file (52 MB).

`nsa-pairs` finds the reviewed WSA judgment through the identifiers in the
`related_docket_numbers` field of the NSA judgment and reads the outcome from its
`decision` field. Only rows with `status == "paired"` are usable; the other
statuses say why a judgment was left out (see the module docstring of
`src/nsa_cassation/data/pairs.py`). `label` is 1 for a granted appeal, 0 for a
dismissed one and empty for mixed and other outcomes. The command also writes
`results/pairing-flow.csv` (records after every step) and
`results/decision-outcomes.csv` (every distinct `decision` text with the outcome
assigned to it), which is the table to read when validating the label rules.

`nsa-label-sample` reads the dataset and the raw files and writes to `results/`
(not to `data/`): `label-validation-sheet.csv`, 300 judgments for a person to
code, and `label-validation-key.csv`, what the rule assigned to them. See
[docs/label-validation.md](../docs/label-validation.md).

`nsa-report` reads the raw files, `interim/pairs.parquet` and the dataset and
writes the report's tables to `results/report-<name>.csv`; it also inserts them
into [docs/data-report.md](../docs/data-report.md).

`nsa-dataset` is the frozen modelling dataset. `<hash>` is the first 12 hex
digits of the file's SHA-256, so two people with the same file name have the same
data; quote it with every result. The version in use is pinned as
`DATASET_VERSION` in `src/nsa_cassation/config.py`, and `nsa-dataset --verify`
checks a copied file against it. Things to know before using it:

- Model inputs are the `wsa_*` columns only. The `nsa_*` columns describe the
  appeal ruling and are there for analysis and for validating the label.
- `label` is 1 for a granted appeal, 0 for a dismissed one and empty for a mixed
  outcome (`nsa_outcome == "mixed"`); drop the empty ones for binary classification.
- `split` follows the date of the WSA judgment (`train` before 2018,
  `validation` 2018, `test` 2019-01-01 to 2020-06-30, `recent` afterwards).
  `recent` holds judgments whose slower appeals were still pending when the
  source was taken, so it is not a representative sample.
- The dataset covers only judgments that were appealed and whose appeal was
  decided, about a quarter of all WSA judgments.

This file is extended with every pipeline step: each new file gets a line saying
which command writes it and what one row is.

Rules:

- `raw/` is write-once. Re-download rather than fix in place.
- Anything in `processed/` that the team shares must be reproducible from `raw/`
  with a script in `src/nsa_cassation/` and must carry a content hash in its name
  or sidecar file so everyone can verify they have the same version.

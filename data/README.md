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

This file is extended with every pipeline step: each new file gets a line saying
which command writes it and what one row is.

Rules:

- `raw/` is write-once. Re-download rather than fix in place.
- Anything in `processed/` that the team shares must be reproducible from `raw/`
  with a script in `src/nsa_cassation/` and must carry a content hash in its name
  or sidecar file so everyone can verify they have the same version.

# nsa-cassation-classifier

Predicting whether a cassation appeal (skarga kasacyjna) against a judgment of a
Polish voivodeship administrative court (WSA) will be granted by the Supreme
Administrative Court (NSA), from the first-instance judgment itself.

The data is [JuDDGES/pl-nsa](https://huggingface.co/datasets/JuDDGES/pl-nsa), a
public collection of Polish administrative court judgments on Hugging Face.

The project started on common-court judgments from SAOS. That source turned out
to cover only a few percent of cases, selected by individual courts and judges;
the pipeline and the source-quality report live in
[saos-appeal-classifier](https://github.com/MateuszSztefek/saos-appeal-classifier).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). It installs the right Python version for you.

```bash
git clone https://github.com/MateuszSztefek/nsa-cassation-classifier.git
cd nsa-cassation-classifier
uv sync                      # creates .venv with runtime + dev dependencies
uv run pre-commit install    # lint and notebook hooks on every commit
```

Run commands inside the environment with `uv run <command>`, or point your IDE at `.venv`.

### Getting the dataset

To work on the dataset you do not need the 31 GB source. Copy two files from the
team's shared drive into `data/processed/`:

```
nsa-cassation-bd624ca242b2.parquet    2.2 GB
nsa-cassation-bd624ca242b2.json
```

then check that the copy is intact and is the version everyone uses:

```bash
uv run nsa-dataset --verify
uv run jupyter lab           # start from notebooks/01_eda_example.ipynb
```

The version is pinned as `DATASET_VERSION` in `src/nsa_cassation/config.py`;
loading another one gives a warning. To keep data on another drive, set the
`DATA_DIR` environment variable to a directory that has `processed/` in it.

### Where to read next

- [docs/data-report.md](docs/data-report.md): **the data and research design
  report**. Its tables come from `uv run nsa-report` (sections 3–5, 7, 8, annex)
  and from [notebooks/02_report_exploration.ipynb](notebooks/02_report_exploration.ipynb)
  (sections 4 and 6), which writes the figures to `docs/img/` and the tables to
  `results/`. Run the notebook after copying the dataset to reproduce them.
  [notebooks/03_report_source_checks.ipynb](notebooks/03_report_source_checks.ipynb)
  (sections 4 and 8) also needs the raw source (`nsa-download`, `nsa-pairs`), and
  [notebooks/04_leak_checks.ipynb](notebooks/04_leak_checks.ipynb) (leakage and
  near-identical texts, sections 2 and 6) needs the raw source for one check.
- [docs/metadata-model.md](docs/metadata-model.md): the metadata model (step 3
  of the analysis plan): inputs, choices made on validation, and the test
  results. Its tables come from
  [notebooks/05_metadata_model.ipynb](notebooks/05_metadata_model.ipynb), whose
  section 3 scores the test data and is not rerun to change any choice.
- [docs/plan.md](docs/plan.md): what is done and what the report still needs.
- [docs/decisions.md](docs/decisions.md): how the dataset is built and why.
- [docs/label-validation.md](docs/label-validation.md): coding the label sample.
- [data/README.md](data/README.md): every file the commands write.
- [CONTRIBUTING.md](CONTRIBUTING.md): branches, commits, code and data rules.

## Layout

```
src/nsa_cassation/     importable package; reusable code goes here, not in notebooks
  config.py            data paths (override with the DATA_DIR environment variable)
  data/                pipeline commands (nsa-download, nsa-pairs, nsa-dataset, nsa-label-sample)
  eda.py               loading the frozen dataset, rate tables and plots for notebooks
  evaluation.py        metrics, court-month bootstrap, calibration, baseline predictions
  models/metadata.py   the metadata model: inputs, encoding, logistic regression, checks
  report.py            nsa-report: generates the tables of docs/data-report.md
notebooks/             exploration, numbered 01_, 02_, ...; outputs are stripped on commit
results/               tables (CSV / JSON) written by the package's commands
docs/                  report, plan, data decisions, coding instructions; docs/img/ holds generated figures
data/                  raw and derived data, ignored by git (see data/README.md)
```

## Tests

```bash
uv run pytest
```

## Workflow

Work happens in short-lived branches merged into `main` through pull requests.
See [CONTRIBUTING.md](CONTRIBUTING.md) for the rules.

## Rebuilding the dataset from the source

Needed only to change the pipeline or to check that it reproduces.

```bash
uv run nsa-download          # JuDDGES/pl-nsa at a pinned revision, 31 GB, into data/raw/pl-nsa
uv run nsa-pairs             # NSA cassation judgment -> reviewed WSA judgment, with the outcome
uv run nsa-dataset           # frozen modelling dataset: data/processed/nsa-cassation-<hash>.parquet
uv run nsa-label-sample      # sample for manual validation of the label, into results/
uv run nsa-report            # tables of the report, into results/ and docs/data-report.md
```

The download is verified against the checksums published by Hugging Face and
can be resumed by running the command again. To keep the data on another drive,
set `DATA_DIR` before running any command.

The choices made on the way (what is paired, how the label is defined, why the
split is by time) are explained in [docs/decisions.md](docs/decisions.md).
Every file the commands write is described in [data/README.md](data/README.md);
the record counts after each step are in `results/pairing-flow.csv` and
`results/dataset-flow.csv`.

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

## Layout

```
src/nsa_cassation/     importable package; reusable code goes here, not in notebooks
  config.py            data paths (override with the DATA_DIR environment variable)
  data/                pipeline commands (nsa-download, nsa-pairs, nsa-dataset)
  eda.py               loading the frozen dataset, rate tables and plots for notebooks
notebooks/             exploration, numbered 01_, 02_, ...; outputs are stripped on commit
results/               tables (CSV / JSON) written by the package's commands
docs/                  project documentation; docs/img/ holds generated figures
data/                  raw and derived data, ignored by git (see data/README.md)
```

## Exploring the dataset

With `nsa-cassation-<hash>.parquet` and its `.json` in `data/processed/` (built
with the commands below or copied from the team's shared drive), start from
`notebooks/01_eda_example.ipynb`:

```bash
uv run jupyter lab
```

## Tests

```bash
uv run pytest
```

## Workflow

Work happens in short-lived branches merged into `main` through pull requests.
See [CONTRIBUTING.md](CONTRIBUTING.md) for the rules.

## Data

```bash
uv run nsa-download          # JuDDGES/pl-nsa at a pinned revision, 31 GB, into data/raw/pl-nsa
uv run nsa-pairs             # NSA cassation judgment -> reviewed WSA judgment, with the outcome
uv run nsa-dataset           # frozen modelling dataset: data/processed/nsa-cassation-<hash>.parquet
```

The download is verified against the checksums published by Hugging Face and
can be resumed by running the command again. To keep the data on another drive,
set `DATA_DIR` before running any command.

Every file the commands write is described in [data/README.md](data/README.md);
the record counts after each step are in `results/pairing-flow.csv` and
`results/dataset-flow.csv`.

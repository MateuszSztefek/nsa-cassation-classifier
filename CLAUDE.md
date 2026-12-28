# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A group project predicting whether a cassation appeal (skarga kasacyjna) against a judgment of a Polish voivodeship administrative court (WSA) will be granted by the Supreme Administrative Court (NSA), using the first-instance judgment as input. The data source is the public Hugging Face dataset `JuDDGES/pl-nsa`.

The data pipeline is being built as `nsa-*` console commands (argparse, registered under `[project.scripts]`, one module each in `src/nsa_cassation/data/`). The chain is `nsa-download` → `nsa-pairs` (pairs each NSA cassation judgment with the WSA judgment it reviews and assigns the outcome label, using the pure rule modules `dockets.py` and `labels.py`) → `nsa-dataset` (attaches WSA text and metadata, writes the frozen, hash-named parquet with a JSON sidecar). `nsa-label-sample` draws and scores the blind sample for manual label validation. `nsa-report` (`src/nsa_cassation/report.py`) computes the tables of `docs/data-report.md` (and some figures in `docs/img/`), writes them to `results/report-*.csv` and replaces the blocks between `<!-- BEGIN table:name -->` / `<!-- END table:name -->` markers in the report; those blocks are never edited by hand, and after any pipeline change the command is rerun and the diff reviewed. `docs/plan.md` says what is done and what is left. The project previously used SAOS common-court data; that work lives in the separate `saos-appeal-classifier` repository and is not part of this one.

## Commands

Everything runs through [uv](https://docs.astral.sh/uv/) (Python 3.12 only, `>=3.12,<3.13`).

```bash
uv sync                          # create .venv with runtime + dev dependencies
uv run pre-commit install        # once per clone
uv run pytest                    # all tests
uv run pytest tests/test_config.py::test_data_dir_defaults_to_repo_data   # a single test
uv run ruff check .              # lint (CI runs this)
uv run ruff format --check .     # format check (CI runs this); drop --check to rewrite
uv lock                          # after any dependency change; commit uv.lock
uv run nsa-dataset --verify      # check the dataset copy against the pinned version
```

CI (`.github/workflows/checks.yml`) runs two jobs, `ruff` and `pytest`, with `uv sync --locked`, so a stale `uv.lock` fails the build.

## Architecture and conventions

- **Paths come from `src/nsa_cassation/config.py`, never from literals or the working directory.** `REPO_ROOT` is derived from the file location, so notebooks in `notebooks/` and commands run from the root resolve the same files. `DATA_DIR` defaults to `<repo>/data` and is overridden by the `DATA_DIR` environment variable. The values are computed at import time, which is why `tests/test_config.py` uses `importlib.reload` after changing the variable.
- **Data tiers under `DATA_DIR`:** `raw/pl-nsa/` is the Hugging Face download and is write-once (re-download, never fix in place); `interim/` is derived and reproducible from raw; `processed/` holds frozen modelling datasets shared with the team outside git. Anything shared from `processed/` must be reproducible from `raw/` by a script in `src/nsa_cassation/` and carry a content hash in its name or a sidecar file.
- **`data/README.md` is part of the pipeline contract:** every pipeline step that writes a new file adds a line saying which command writes it and what one row is. The README's "Data" section is updated at the same time.
- **Pipeline commands check their own output:** each command asserts the invariants of the file it writes (unique keys, date order, label defined only where it should be) and writes a record-flow table to `results/`, so a count that changes is visible in the diff.
- **Tests run without the data.** `tests/` uses small hand-written frames; set or unset `DATA_DIR` must not change the result (see `tests/test_config.py`).
- **The dataset version is pinned** as `DATASET_VERSION` in `config.py` (first 12 hex digits of the file's SHA-256). `eda.find_dataset` prefers it and warns about any other; a rebuild that yields a new hash must update the pin, `docs/decisions.md` and the tables in `results/` together.
- **`docs/decisions.md` records every data decision with its reason, cost and numbers.** A change to pairing, label rules, filters, columns or the split updates that file in the same change, including the counts it quotes.
- **Leakage rule for the dataset:** model inputs are `wsa_*` columns only. `nsa_*` columns are outcome-side and never inputs, and the source fields `finality` and `related_docket_numbers` of a WSA record are filled in after the appeal, so they must not be added to the dataset. `split` is temporal by WSA judgment date; do not add random folds.
- **Outputs:** tables go to `results/` (`config.RESULTS_DIR`) as CSV or JSON together with the hash of the dataset they were computed on; generated figures go to `docs/img/` (`config.FIGURES_DIR`).
- **`src/nsa_cassation/eda.py` is the notebooks' toolbox** (`load_dataset`, `add_features`, `labelled`, `granted_by`, plots, `save_table` / `save_figure`); `notebooks/01_eda_example.ipynb` shows the pattern. `load_dataset` skips the multi-gigabyte text columns unless asked. The plot style is applied with `plt.rcParams.update` at import on purpose: wrapping plots in `plt.rc_context` stops figures from showing in notebooks. To check a notebook, execute it into a scratch directory with `uv run jupyter nbconvert --to notebook --execute <nb> --output-dir <dir>`; committed notebooks carry no outputs.
- **The report's other numbers come from notebooks:** `02_report_exploration` (sections 2, 4, 6; needs the dataset), `03_report_source_checks` (sections 4, 8; needs the raw source and pairs file) and `04_leak_checks` (leakage and near-identical texts, sections 2, 6; the keyword check needs the raw source). Each writes its tables to `results/` with the dataset hash; rerun the notebook after a change and review the diff. `scripts/run_rysy_report.sh` runs the pipeline and `nsa-report` as a Slurm job on the ICM Rysy cluster.
- **Models:** `src/nsa_cassation/evaluation.py` scores every model the same way (AUC, average precision, Brier, court-month bootstrap with paired differences, calibration, Platt recalibration, the constant and lookup-rule baselines); each model has a module in `src/nsa_cassation/models/` (`metadata.py` so far). `notebooks/05_metadata_model.ipynb` makes the metadata model's choices on validation (sections 1–2) and scores the test data once (section 3); its tables are `results/model-metadata-*.csv` and its write-up, with the results, is `docs/metadata-model.md` (not the data report). Do not rerun section 3 to change a choice.
- **Reusable code lives in the package; notebooks only import it.** Notebooks are named `NN_short_topic.ipynb`, and `nbstripout` strips their outputs on commit.
- **Parsing code (docket numbers, label rules) needs tests**, with a case added for every new pattern.
- **Dependencies stay minimal:** a runtime dependency is added only when a script needs it; development-only tools go in the `dev` dependency group.
- Public functions get type hints and a one-line docstring. Ruff line length is 100.

## Git workflow

- `main` is protected: changes land through pull requests from short-lived branches named after what they do (`download-client`, `fix-date-parsing`), with no prefix. A pull request needs one approval and green checks.
- Commit messages: English, imperative mood, first line under 72 characters, no `feat:` / `chore:` prefixes, a body only when the why is not obvious from the diff.
- Never commit anything from `data/`. Pre-commit rejects files over 1 MB, but small data files are unwanted too.
- If a pre-commit hook rewrites a file, stage it again and commit.

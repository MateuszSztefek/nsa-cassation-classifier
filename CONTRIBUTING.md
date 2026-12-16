# Contributing

## Branches and pull requests

- `main` is protected. Nothing lands on it except through a pull request.
- Branch from `main` and name the branch after what it does: `download-client`,
  `fix-date-parsing`, `eda-label-distribution`. No prefix required.
- A pull request needs one approval from another team member and green checks (lint and tests)
  The author merges it and deletes the branch.
- Update your branch from `main` before asking for review if it has drifted.

## Commits

- Imperative mood, English, first line under 72 characters:
  `Add dataset download command`, `Handle OCR-corrupted judgment dates`.
- Add a body only when the *why* is not obvious from the diff.
- No prefixes like `feat:` or `chore:`.

## Code

- Reusable code lives in `src/nsa_cassation/`. Notebooks import from it; they do
  not define functions that another notebook will need.
- `ruff` is the linter and formatter; `pre-commit` runs it for you. If a hook
  rewrites a file, stage it again and commit.
- Parsing code (docket numbers, label rules) has tests in `tests/`; run
  `uv run pytest` before a pull request and add a case for every new pattern.
- Keep dependencies minimal. A runtime dependency is added only when a script
  needs it; anything used just for development goes to the `dev` group in
  `pyproject.toml`. Run `uv lock` after changing dependencies and commit `uv.lock`.
- Type hints and a one-line docstring on public functions.

## Data and results

- Never commit anything from `data/`. The pre-commit hook rejects files over 1 MB
  as a safety net, but small data files are not welcome either.
- Data lives in `data/` by default. To keep it elsewhere, set the `DATA_DIR`
  environment variable; never write a path to your own disk into code or notebooks,
  use the constants in `src/nsa_cassation/config.py`.
- Everyone works on the dataset version pinned as `DATASET_VERSION` in
  `config.py`. Check your copy with `uv run nsa-dataset --verify` and quote the
  hash with every number you report.
- Experiment results go to `results/` as CSV or JSON together with the hash of
  the dataset they were computed on, so a table in a pull request can be reproduced.
  In a notebook, `eda.save_table` and `eda.save_figure` do this.
- Model inputs are the `wsa_*` columns only. The `nsa_*` columns describe the
  appeal ruling and would leak the outcome.

## Changing the pipeline

- A change to pairing, label rules, filters, columns or the split changes the
  dataset. In the same pull request: rebuild it, update `DATASET_VERSION`,
  update [docs/decisions.md](docs/decisions.md) including the numbers it quotes,
  commit the regenerated tables in `results/`, and share the new files.
- Pipeline commands check their own output with assertions. A failing assertion
  is a bug to fix, not a check to remove.
- A new file written by a command gets a line in [data/README.md](data/README.md).

## The report

- Text goes into [docs/data-report.md](docs/data-report.md). Tables between
  `BEGIN table` and `END table` markers are written by `uv run nsa-report`; never
  edit them by hand. A new table is a function in `src/nsa_cassation/report.py`
  plus a pair of markers in the report.
- Figures are saved with `eda.save_figure` to `docs/img/` and linked from the text.
- Write for a reader who knows neither this repository nor the course: define
  every term, and give the source file of every number.

## Notebooks

- Name them `NN_short_topic.ipynb`, for example `01_eda_pairs.ipynb`. Numbers give reading order.
- Outputs are stripped automatically on commit by `nbstripout`. If a plot is
  worth keeping, save it to `results/` or paste it into the pull request.

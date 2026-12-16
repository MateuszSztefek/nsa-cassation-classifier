"""Project-wide paths.

Set the ``DATA_DIR`` environment variable to keep data outside the repository
(for example on a larger drive). Defaults to the ``data/`` directory of the
repository, whatever the current working directory is, so notebooks in
``notebooks/`` and commands run from the root see the same files.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data")).resolve()

RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "docs" / "img"

HF_DATASET = "JuDDGES/pl-nsa"
# Dataset commit of 2025-04-24, pinned so that everyone downloads the same files.
HF_REVISION = "595f2301210eb513c392b437153aa2c5f6683240"
NSA_RAW_DIR = RAW_DIR / "pl-nsa"

PAIRS_PATH = INTERIM_DIR / "pairs.parquet"
DATASET_NAME = "nsa-cassation"  # processed/<name>-<hash>.parquet and .json
# First 12 hex digits of the SHA-256 of the dataset version the team works on.
# Update it, together with docs/decisions.md, whenever nsa-dataset gives a new hash.
DATASET_VERSION = "bd624ca242b2"

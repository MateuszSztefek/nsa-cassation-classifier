"""Manual validation of the outcome label: draw a sample to code by hand, then score it.

``nsa-label-sample`` draws rows of the frozen dataset and writes two files to
``results/``:

- ``label-validation-sheet.csv``  what a coder sees: the operative part of the
  NSA judgment, a link to the full judgment, the paired WSA docket number, and
  empty columns to fill in. It does not show the outcome the pipeline assigned,
  so the coding is blind.
- ``label-validation-key.csv``    the assigned outcome and the stratum of every
  sampled row. Do not open it before coding.

The sample has four strata. Three are random rows per assigned outcome
(``dismissed``, ``granted``, ``mixed``); they estimate how often each label is
right. The fourth, ``rare_text``, is drawn from rows whose ``decision`` text is
unusual (few judgments share it), where a rule is most likely to fail.

``nsa-label-sample --score SHEET [SHEET ...]`` compares filled sheets with the
key, prints the agreement and writes ``label-validation-summary.csv``. With two
sheets it also reports the agreement between the two coders.

Instructions for coders are in ``docs/label-validation.md``.

Usage::

    nsa-label-sample
    nsa-label-sample --score results/label-validation-sheet-anna.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from nsa_cassation import config, eda
from nsa_cassation.data.download import file_index
from nsa_cassation.data.labels import OUTCOMES

log = logging.getLogger(__name__)

SHEET_NAME = "label-validation-sheet.csv"
KEY_NAME = "label-validation-key.csv"
SUMMARY_NAME = "label-validation-summary.csv"
PORTAL = "https://orzeczenia.nsa.gov.pl"  # judgment identifiers are paths on this site

STRATUM_SIZES = {"dismissed": 100, "granted": 100, "mixed": 50, "rare_text": 50}
RARE_TEXT_MAX = 20  # a decision text shared by at most this many rows is "rare"
SEED = 20261211

KEY_COLUMNS = [
    "sample_id",
    "stratum",
    "nsa_judgment_id",
    "wsa_judgment_id",
    "nsa_decision",
    "nsa_outcome",
]
SHEET_COLUMNS = [
    "sample_id",
    "nsa_docket_number",
    "nsa_date",
    "nsa_url",
    "nsa_sentence",
    "wsa_docket_number",
    "wsa_date",
    "wsa_court",
    "wsa_url",
    "human_outcome",
    "human_pair_ok",
    "coder",
    "comment",
]
PAIR_ANSWERS = {"yes": True, "y": True, "tak": True, "no": False, "n": False, "nie": False}


def draw_sample(
    dataset: pd.DataFrame,
    sizes: dict[str, int] | None = None,
    rare_text_max: int = RARE_TEXT_MAX,
    seed: int = SEED,
) -> pd.DataFrame:
    """Stratified sample of dataset rows, in random order, with ``sample_id`` and ``stratum``.

    The result depends only on the dataset and the arguments, not on row order.
    """
    sizes = sizes or STRATUM_SIZES
    pool = dataset.sort_values("wsa_judgment_id").reset_index(drop=True)
    parts = []
    for stratum, size in sizes.items():
        if stratum == "rare_text":
            continue
        rows = pool[pool["nsa_outcome"] == stratum]
        parts.append(rows.sample(min(size, len(rows)), random_state=seed).assign(stratum=stratum))
    taken = pd.concat(parts)["wsa_judgment_id"] if parts else pd.Series(dtype=str)
    if sizes.get("rare_text"):
        frequency = pool["nsa_decision"].map(pool["nsa_decision"].value_counts())
        rare = pool[(frequency <= rare_text_max) & ~pool["wsa_judgment_id"].isin(taken)]
        size = min(sizes["rare_text"], len(rare))
        parts.append(rare.sample(size, random_state=seed).assign(stratum="rare_text"))
    sample = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    sample.insert(0, "sample_id", [f"S{i:03d}" for i in range(1, len(sample) + 1)])
    return sample


def read_sentences(raw_dir: Path, judgment_ids: pd.Series) -> pd.Series:
    """Operative part (``sentence``) of the given judgments, indexed by ``judgment_id``."""
    files = sorted((raw_dir / "data").glob("*.parquet"), key=lambda p: file_index(f"data/{p.name}"))
    if not files:
        raise RuntimeError(f"no parquet files in {raw_dir / 'data'}; run nsa-download first")
    wanted = pa.array(judgment_ids, pa.string())
    parts = [
        pq.read_table(
            path, columns=["judgment_id", "sentence"], filters=[("judgment_id", "in", wanted)]
        ).to_pandas()
        for path in files
    ]
    sentences = pd.concat(parts).set_index("judgment_id")["sentence"]
    return sentences.map(lambda text: " ".join(text.split()) if isinstance(text, str) else text)


def make_sheet(sample: pd.DataFrame, sentences: pd.Series) -> pd.DataFrame:
    """The coder's sheet for a sample: no assigned outcome, empty answer columns."""
    sheet = sample.copy()
    sheet["nsa_sentence"] = sheet["nsa_judgment_id"].map(sentences)
    sheet["nsa_url"] = PORTAL + sheet["nsa_judgment_id"]
    sheet["wsa_url"] = PORTAL + sheet["wsa_judgment_id"]
    for column in ("nsa_date", "wsa_date"):
        sheet[column] = pd.to_datetime(sheet[column]).dt.date
    for column in ("human_outcome", "human_pair_ok", "coder", "comment"):
        sheet[column] = ""
    return sheet[SHEET_COLUMNS]


def read_sheet(path: Path) -> pd.DataFrame:
    """A sheet as saved by a spreadsheet program: comma or semicolon separated."""
    sheet = pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="utf-8-sig")
    missing = {"sample_id", "human_outcome"} - set(sheet.columns)
    if missing:
        raise RuntimeError(f"{path} has no column {sorted(missing)}")
    sheet["human_outcome"] = sheet["human_outcome"].fillna("").str.strip().str.lower()
    unknown = set(sheet["human_outcome"]) - set(OUTCOMES) - {""}
    if unknown:
        raise RuntimeError(f"{path}: human_outcome must be one of {OUTCOMES}, found {unknown}")
    answers = sheet.get("human_pair_ok", pd.Series("", index=sheet.index)).fillna("")
    sheet["human_pair_ok"] = answers.str.strip().str.lower().map(PAIR_ANSWERS).astype("boolean")
    return sheet


def score(sheet: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """Agreement between a filled sheet and the assigned outcomes, per stratum.

    One row per stratum plus ``all``: sampled rows, rows coded so far, rows where
    the coder's outcome equals the assigned one and their share, and for the
    pairing question the rows answered and those answered "yes".
    """
    merged = key.merge(sheet[["sample_id", "human_outcome", "human_pair_ok"]], on="sample_id")
    merged["coded"] = merged["human_outcome"] != ""
    merged["agree"] = merged["coded"] & (merged["human_outcome"] == merged["nsa_outcome"])
    merged["pair_answered"] = merged["human_pair_ok"].notna()
    merged["pair_ok"] = merged["human_pair_ok"].fillna(False).astype(bool)
    columns = ["coded", "agree", "pair_answered", "pair_ok"]
    table = merged.groupby("stratum", sort=False)[columns].sum()
    table.insert(0, "sampled", merged.groupby("stratum", sort=False).size())
    table.loc["all"] = table.sum()
    table["agree_share"] = (table["agree"] / table["coded"]).round(4)
    table["pair_ok_share"] = (table["pair_ok"] / table["pair_answered"]).round(4)
    return table.reset_index()


def confusion(sheet: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """Assigned outcome (rows) against the coder's outcome (columns), coded rows only."""
    merged = key.merge(sheet[["sample_id", "human_outcome"]], on="sample_id")
    merged = merged[merged["human_outcome"] != ""]
    return pd.crosstab(merged["nsa_outcome"], merged["human_outcome"])


def coder_agreement(first: pd.DataFrame, second: pd.DataFrame) -> dict[str, float]:
    """Share of equal outcomes and Cohen's kappa for rows coded in both sheets."""
    both = first[["sample_id", "human_outcome"]].merge(
        second[["sample_id", "human_outcome"]], on="sample_id", suffixes=("_1", "_2")
    )
    both = both[(both["human_outcome_1"] != "") & (both["human_outcome_2"] != "")]
    if both.empty:
        return {"rows": 0, "agreement": float("nan"), "kappa": float("nan")}
    observed = float((both["human_outcome_1"] == both["human_outcome_2"]).mean())
    shares_1 = both["human_outcome_1"].value_counts(normalize=True)
    shares_2 = both["human_outcome_2"].value_counts(normalize=True)
    expected = float((shares_1 * shares_2).dropna().sum())
    kappa = (observed - expected) / (1 - expected) if expected < 1 else float("nan")
    return {"rows": len(both), "agreement": round(observed, 4), "kappa": round(kappa, 4)}


def run_sample(raw_dir: Path, results: Path, dataset_path: Path | None, force: bool) -> None:
    sheet_path, key_path = results / SHEET_NAME, results / KEY_NAME
    if sheet_path.exists() and not force:
        raise RuntimeError(f"{sheet_path} exists; a coded sheet must not be lost, use --force")
    columns = [
        "wsa_judgment_id",
        "wsa_docket_number",
        "wsa_date",
        "wsa_court",
        "nsa_judgment_id",
        "nsa_docket_number",
        "nsa_date",
        "nsa_decision",
        "nsa_outcome",
    ]
    dataset = eda.load_dataset(dataset_path, columns=columns)
    sample = draw_sample(dataset)
    sheet = make_sheet(sample, read_sentences(raw_dir, sample["nsa_judgment_id"]))
    if sheet["nsa_sentence"].isna().any():
        raise RuntimeError("some sampled NSA judgments were not found in the raw files")
    results.mkdir(parents=True, exist_ok=True)
    # utf-8-sig so that spreadsheet programs read Polish letters correctly
    sheet.to_csv(sheet_path, index=False, encoding="utf-8-sig", lineterminator="\n")
    sample[KEY_COLUMNS].assign(dataset_sha256=dataset.attrs["sha256"]).to_csv(
        key_path, index=False, lineterminator="\n"
    )
    log.info(
        "wrote %s and %s: %d rows, strata %s",
        sheet_path,
        key_path.name,
        len(sample),
        sample["stratum"].value_counts().to_dict(),
    )


def run_score(sheets: list[Path], results: Path) -> None:
    key = pd.read_csv(results / KEY_NAME, dtype=str)
    filled = [read_sheet(path) for path in sheets]
    tables = []
    for path, sheet in zip(sheets, filled, strict=True):
        table = score(sheet, key)
        tables.append(table.assign(sheet=path.name))
        log.info("%s\n%s", path.name, table.to_string(index=False))
        log.info("assigned (rows) against coder (columns)\n%s", confusion(sheet, key).to_string())
    summary = pd.concat(tables).assign(dataset_sha256=key["dataset_sha256"].iloc[0])
    summary.to_csv(results / SUMMARY_NAME, index=False, lineterminator="\n")
    if len(filled) == 2:
        log.info("agreement between the two coders: %s", coder_agreement(*filled))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nsa-label-sample",
        description="Draw a sample for manual validation of the outcome label, or score it.",
    )
    parser.add_argument(
        "--score",
        nargs="+",
        type=Path,
        metavar="SHEET",
        help="score filled sheets instead of drawing a sample",
    )
    parser.add_argument(
        "--raw", type=Path, default=config.NSA_RAW_DIR, help="directory written by nsa-download"
    )
    parser.add_argument("--dataset", type=Path, default=None, help="dataset parquet file")
    parser.add_argument(
        "--results", type=Path, default=config.RESULTS_DIR, help="directory for the CSV files"
    )
    parser.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr
    )
    try:
        if args.score:
            run_score(args.score, args.results)
        else:
            run_sample(args.raw, args.results, args.dataset, args.force)
    except (RuntimeError, FileNotFoundError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

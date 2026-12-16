"""Generate the tables of the data report and put them into the report file.

``docs/data-report.md`` holds the text. Wherever it needs a table it has a pair
of marker lines::

    <!-- BEGIN table:record-flow -->
    <!-- END table:record-flow -->

``nsa-report`` computes every table from the raw files, ``pairs.parquet`` and
the frozen dataset, writes it to ``results/report-<name>.csv`` and replaces what
is between the markers with the same table in Markdown. Numbers in the report's
tables are therefore never typed in; after a change to the pipeline, rerun the
command and review the diff.

Usage::

    nsa-report
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from nsa_cassation import config, eda
from nsa_cassation.data.dockets import FIRST_INSTANCE_REPERTORIES, repertory
from nsa_cassation.data.download import META_NAME
from nsa_cassation.data.pairs import NSA_COURT, WSA_JUDGMENT_PREFIX, read_source
from nsa_cassation.data.validation import read_sentences

log = logging.getLogger(__name__)

REPORT_PATH = config.REPO_ROOT / "docs" / "data-report.md"
WSA_COURT_PREFIX = "Wojewódzki Sąd Administracyjny"

# Source field and meaning of every dataset column, for the data dictionary.
DICTIONARY = {
    "wsa_judgment_id": ("judgment_id", "Identifier of the WSA judgment in the court database"),
    "wsa_docket_number": ("docket_number", "Docket number of the WSA case"),
    "wsa_date": ("judgment_date", "Day the WSA judgment was given"),
    "wsa_submission_date": ("submission_date", "Day the complaint reached the WSA"),
    "wsa_court": ("court_name", "Name of the voivodeship administrative court"),
    "wsa_repertory": (
        "docket_number",
        "Repertory symbol parsed from the docket number: SA (complaint against an act) "
        "or SAB (complaint against inaction)",
    ),
    "wsa_judgment_type": ("judgment_type", "Type of ruling and court, as published"),
    "wsa_judges": ("judges", "Judges on the panel"),
    "wsa_presiding_judge": ("presiding_judge", "Presiding judge"),
    "wsa_judge_rapporteur": ("judge_rapporteur", "Judge rapporteur"),
    "wsa_case_type": ("case_type_description", "Subject codes of the case with descriptions"),
    "wsa_keywords": ("keywords", "Subject keywords assigned by the court"),
    "wsa_challenged_authority": ("challenged_authority", "Authority whose act was challenged"),
    "wsa_decision": ("decision", "What the WSA ruled, as short standard phrases"),
    "wsa_legal_bases": ("extracted_legal_bases", "Legal provisions cited, as listed by the court"),
    "wsa_thesis": ("thesis", "Headnote, where the court wrote one"),
    "wsa_sentence": ("sentence", "Operative part of the WSA judgment"),
    "wsa_reasons": ("reasons_for_judgment", "Statement of reasons of the WSA judgment"),
    "wsa_dissenting_opinion": ("dissenting_opinion", "Dissenting opinion, if any"),
    "wsa_reasons_chars": (
        "reasons_for_judgment",
        "Length of the statement of reasons in characters, without surrounding whitespace",
    ),
    "nsa_judgment_id": ("judgment_id", "Identifier of the NSA judgment"),
    "nsa_docket_number": ("docket_number", "Docket number of the cassation case"),
    "nsa_date": ("judgment_date", "Day the NSA judgment was given"),
    "nsa_chamber": (
        "docket_number",
        "Chamber of NSA, from the repertory symbol: general (OSK), financial (FSK), "
        "commercial (GSK)",
    ),
    "nsa_decision": ("decision", "What NSA ruled, as short standard phrases"),
    "nsa_outcome": ("decision", "Outcome class assigned by rule: dismissed, granted or mixed"),
    "label": ("decision", "1 if the appeal was granted, 0 if dismissed, empty if mixed"),
    "split": ("judgment_date", "train, validation, test or recent, by the day of the WSA judgment"),
}

# Reason a record drops out at each pairing status, and who makes the selection.
PAIRING_STEPS = [
    (
        "no_wsa_link",
        "Lists a WSA judgment among its related rulings",
        "no WSA judgment among the related rulings in the source",
        "source",
    ),
    (
        "several_wsa_links",
        "Lists exactly one WSA judgment",
        "several WSA judgments listed (the case history); the one under review is not marked",
        "team",
    ),
    (
        "wsa_not_in_source",
        "The WSA judgment is in the source",
        "linked WSA judgment is not in the source",
        "source",
    ),
    (
        "wsa_not_earlier",
        "The WSA judgment is older than the NSA judgment",
        "dates contradict the order of instances",
        "team",
    ),
    (
        "same_wsa_conflict",
        "No conflicting NSA judgments on the same WSA judgment",
        "several NSA judgments on one WSA judgment with different outcomes",
        "team",
    ),
    (
        "same_wsa_duplicate",
        "One NSA judgment per WSA judgment",
        "further NSA judgments on one WSA judgment with the same outcome; the earliest is kept",
        "team",
    ),
]


# --- tables ------------------------------------------------------------------


def source_scope(judgments: pd.DataFrame) -> pd.DataFrame:
    """Records in the source by court and kind of ruling, with the range of years."""
    court = pd.Series("other courts and bodies", index=judgments.index)
    court[judgments["court_name"].str.startswith(WSA_COURT_PREFIX)] = (
        "voivodeship administrative courts (WSA)"
    )
    court[judgments["court_name"] == NSA_COURT] = "Supreme Administrative Court (NSA)"
    first_word = judgments["judgment_type"].str.split().str[0]
    kind = first_word.map({"Wyrok": "judgments", "Postanowienie": "orders"}).fillna("other rulings")
    year = judgments["judgment_date"].dt.year
    table = pd.crosstab(court, kind).reindex(columns=["judgments", "orders", "other rulings"])
    table["all"] = table.sum(axis=1)
    table["first year"] = year.groupby(court).min()
    table["last year"] = year.groupby(court).max()
    table = table.sort_values("all", ascending=False)
    total = table[["judgments", "orders", "other rulings", "all"]].sum()
    table.loc["all records"] = [*total, year.min(), year.max()]
    table.index.name = "court"
    return table.reset_index()


def record_flow(
    n_source: int, pairs: pd.DataFrame, dataset_flow: list[tuple[str, int]]
) -> pd.DataFrame:
    """Records left after every step, how many dropped out, why, and who selects."""
    rows: list[tuple[str, int, int | None, str, str]] = [
        ("Records in the source", n_source, None, "", ""),
        (
            "NSA cassation judgments (judgment of NSA, repertory OSK, FSK or GSK)",
            len(pairs),
            n_source - len(pairs),
            "outside the question: rulings of other courts, orders, other kinds of NSA cases "
            "(WSA judgments return below as the reviewed side of a pair)",
            "team",
        ),
    ]
    left = len(pairs)
    counts = pairs["status"].astype(str).value_counts()
    for status, step, reason, by in PAIRING_STEPS:
        dropped = int(counts.get(status, 0))
        left -= dropped
        rows.append((step, left, dropped, reason, by))
    steps = dict(dataset_flow)
    merits = steps["NSA ruling decides the appeal on the merits"]
    reasons = steps["WSA judgment has a statement of reasons"]
    rows += [
        (
            "NSA ruling decides the appeal on the merits",
            merits,
            left - merits,
            "reopened or discontinued proceedings, rejected appeals, empty decision field",
            "team",
        ),
        (
            "WSA judgment has a statement of reasons (rows of the dataset)",
            reasons,
            merits - reasons,
            "no statement of reasons in the source; it is the main model input",
            "team",
        ),
        (
            "of which with a binary label",
            steps["with a binary label"],
            reasons - steps["with a binary label"],
            "mixed outcome; kept in the dataset without a label",
            "team",
        ),
    ]
    table = pd.DataFrame(rows, columns=["step", "records", "dropped", "reason", "selection by"])
    table["dropped"] = table["dropped"].astype("Int64")
    return table


def outcomes(pairs: pd.DataFrame, dataset: pd.DataFrame) -> pd.DataFrame:
    """Outcome classes among all cassation judgments and among the rows of the dataset."""
    everything = pairs["nsa_outcome"].value_counts()
    kept = dataset["nsa_outcome"].value_counts()
    table = pd.DataFrame({"cassation judgments": everything})
    table["share"] = table["cassation judgments"] / table["cassation judgments"].sum()
    table["rows of the dataset"] = kept.reindex(table.index).fillna(0).astype(int)
    table["share of the dataset"] = table["rows of the dataset"] / len(dataset)
    table.index.name = "outcome"
    return table.reset_index()


def splits(sidecar: dict[str, Any]) -> pd.DataFrame:
    """Rows, date range and granted share of every split."""
    table = pd.DataFrame(sidecar["splits"])
    table = table.rename(
        columns={
            "wsa_date_min": "first WSA judgment",
            "wsa_date_max": "last WSA judgment",
            "labelled": "with a binary label",
            "granted_share": "granted share",
        }
    )
    return table


def appeal_share_by_year(judgments: pd.DataFrame, dataset: pd.DataFrame) -> pd.DataFrame:
    """Per year: first-instance WSA judgments in the source and how many are in the dataset."""
    wsa = judgments[
        judgments["judgment_type"].str.startswith(WSA_JUDGMENT_PREFIX)
        & judgments["docket_number"].map(repertory).isin(FIRST_INSTANCE_REPERTORIES)
    ]
    year = wsa["judgment_date"].dt.year
    in_dataset = wsa["judgment_id"].isin(dataset["wsa_judgment_id"])
    table = pd.DataFrame(
        {
            "WSA judgments in the source": year.value_counts(),
            "in the dataset": year[in_dataset].value_counts(),
        }
    ).sort_index()
    table = table[table.index >= 2004].fillna(0).astype(int)
    table["share"] = table["in the dataset"] / table["WSA judgments in the source"]
    table.index.name = "year of the WSA judgment"
    return table.reset_index()


def _rate(name: str, labels: pd.Series) -> tuple[str, int, int, float]:
    labels = labels.dropna().astype(int)
    return name, len(labels), int(labels.sum()), float(labels.mean())


def decision_effects(pairs: pd.DataFrame, dataset: pd.DataFrame) -> pd.DataFrame:
    """Granted share in the groups that a filtering decision removes or keeps."""
    paired = pairs[
        (pairs["status"] == "paired") & pairs["nsa_outcome"].isin(["dismissed", "granted", "mixed"])
    ]
    no_reasons = paired[~paired["wsa_judgment_id"].isin(dataset["wsa_judgment_id"])]
    other = pairs[pairs["status"] != "paired"]
    rows = [
        _rate("Rows of the dataset", dataset["label"]),
        _rate("Dropped: WSA judgment has no statement of reasons", no_reasons["label"]),
        _rate(
            "Dropped: NSA judgment lists several WSA judgments",
            other.loc[other["status"] == "several_wsa_links", "label"],
        ),
        _rate(
            "Dropped: NSA judgment lists no WSA judgment",
            other.loc[other["status"] == "no_wsa_link", "label"],
        ),
        _rate(
            "Kept: complaints against an act (SA)",
            dataset.loc[dataset["wsa_repertory"] == "SA", "label"],
        ),
        _rate(
            "Kept: complaints against inaction (SAB)",
            dataset.loc[dataset["wsa_repertory"] == "SAB", "label"],
        ),
    ]
    columns = ["group", "with a binary label", "granted", "granted share"]
    return pd.DataFrame(rows, columns=columns)


def _squash(text: Any) -> str:
    return re.sub(r"\s+", "", text).lower() if isinstance(text, str) else ""


def pairing_check(pairs: pd.DataFrame, sentences: pd.Series) -> pd.DataFrame:
    """How many paired NSA judgments name the paired WSA docket number in their operative part."""
    paired = pairs[pairs["status"] == "paired"]
    text = paired["nsa_judgment_id"].map(sentences).map(_squash)
    docket = paired["wsa_docket_number"].map(_squash)
    named = [d in t for d, t in zip(docket, text, strict=True)]
    hits = int(sum(named))
    rows = [
        ("Paired NSA judgments", len(paired), 1.0),
        ("operative part contains the paired WSA docket number", hits, hits / len(paired)),
        ("does not contain it", len(paired) - hits, 1 - hits / len(paired)),
    ]
    return pd.DataFrame(rows, columns=["group", "judgments", "share"])


def data_dictionary(sidecar: dict[str, Any]) -> pd.DataFrame:
    """Every dataset column with its role, type, source field, share of missing values, meaning."""
    table = pd.DataFrame(sidecar["columns"])
    missing = set(table["column"]) - set(DICTIONARY)
    if missing:
        raise RuntimeError(f"no description in report.DICTIONARY for {sorted(missing)}")
    table["source field"] = table["column"].map(lambda c: DICTIONARY[c][0])
    table["missing"] = 1 - table["filled_share"]
    table["meaning"] = table["column"].map(lambda c: DICTIONARY[c][1])
    return table[["column", "role", "type", "source field", "missing", "meaning"]]


# --- Markdown ----------------------------------------------------------------


def _cell(value: Any, column: str) -> str:
    if value is None or value is pd.NA or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, float):
        if "share" in column or column == "missing":
            return f"{value:.1%}"
        return f"{value:,.0f}"
    if isinstance(value, int) or hasattr(value, "is_integer"):
        return str(value) if "year" in column else f"{int(value):,}"
    text = str(value)
    return f"`{text}`" if column in ("column", "source field") else text.replace("|", "\\|")


def to_markdown(table: pd.DataFrame) -> str:
    """A table as GitHub-flavoured Markdown: numbers right-aligned, shares as percentages."""
    numeric = [pd.api.types.is_numeric_dtype(table[c]) for c in table.columns]
    lines = [
        "| " + " | ".join(table.columns) + " |",
        "| " + " | ".join("---:" if n else "---" for n in numeric) + " |",
    ]
    for row in table.itertuples(index=False):
        cells = [_cell(v, c) for v, c in zip(row, table.columns, strict=True)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def inject(text: str, name: str, body: str) -> str:
    """Replace what is between the ``table:<name>`` markers of ``text`` with ``body``."""
    begin, end = f"<!-- BEGIN table:{name} -->", f"<!-- END table:{name} -->"
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
    if not pattern.search(text):
        raise KeyError(name)
    return pattern.sub(lambda _: f"{begin}\n{body}\n{end}", text)


def update_report(path: Path, tables: dict[str, pd.DataFrame]) -> list[str]:
    """Put the tables into the report; returns the names that have no markers there."""
    text = path.read_text(encoding="utf-8")
    absent = []
    for name, table in tables.items():
        note = f"*Source: `results/report-{name}.csv`, written by `nsa-report`.*"
        try:
            text = inject(text, name, f"{to_markdown(table)}\n\n{note}")
        except KeyError:
            absent.append(name)
    path.write_text(text, encoding="utf-8", newline="\n")
    return absent


# --- command -----------------------------------------------------------------


def build_tables(raw_dir: Path, pairs_path: Path, dataset_path: Path) -> dict[str, pd.DataFrame]:
    """Compute every table of the report."""
    meta = json.loads((raw_dir / META_NAME).read_text(encoding="utf-8"))
    sidecar = eda.load_sidecar(dataset_path)
    if sidecar["source"]["revision"] != meta["revision"]:
        raise RuntimeError("the dataset was built from another revision of the source")
    judgments, _ = read_source(raw_dir)
    pairs = pd.read_parquet(pairs_path)
    columns = ["wsa_judgment_id", "wsa_repertory", "nsa_outcome", "label"]
    dataset = eda.load_dataset(dataset_path, columns=columns)
    paired_ids = pairs.loc[pairs["status"] == "paired", "nsa_judgment_id"]
    return {
        "source-scope": source_scope(judgments),
        "record-flow": record_flow(len(judgments), pairs, [tuple(s) for s in sidecar["flow"]]),
        "appeal-share-by-year": appeal_share_by_year(judgments, dataset),
        "decision-effects": decision_effects(pairs, dataset),
        "pairing-check": pairing_check(pairs, read_sentences(raw_dir, paired_ids)),
        "outcomes": outcomes(pairs, dataset),
        "splits": splits(sidecar),
        "data-dictionary": data_dictionary(sidecar),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nsa-report", description="Generate the tables of the data report."
    )
    parser.add_argument(
        "--raw", type=Path, default=config.NSA_RAW_DIR, help="directory written by nsa-download"
    )
    parser.add_argument(
        "--pairs", type=Path, default=config.PAIRS_PATH, help="file written by nsa-pairs"
    )
    parser.add_argument("--dataset", type=Path, default=None, help="dataset parquet file")
    parser.add_argument(
        "--results", type=Path, default=config.RESULTS_DIR, help="directory for the CSV tables"
    )
    parser.add_argument("--report", type=Path, default=REPORT_PATH, help="report file to update")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr
    )
    try:
        dataset_path = args.dataset or eda.find_dataset()
        tables = build_tables(args.raw, args.pairs, dataset_path)
    except (RuntimeError, FileNotFoundError) as exc:
        log.error("%s", exc)
        return 1
    digest = eda.load_sidecar(dataset_path)["sha256"]
    args.results.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.assign(dataset_sha256=digest).to_csv(
            args.results / f"report-{name}.csv", index=False, lineterminator="\n"
        )
    log.info("wrote %d tables to %s", len(tables), args.results)
    if args.report.exists():
        absent = update_report(args.report, tables)
        log.info("updated %s%s", args.report, f"; no markers for {absent}" if absent else "")
    else:
        log.warning("%s not found, tables were not inserted", args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())

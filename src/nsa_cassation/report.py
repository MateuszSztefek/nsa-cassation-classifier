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

# Official annual statistics published by NSA at https://www.nsa.gov.pl/dokumenty/statystyki-nsa/
# (files "2_skargi_kasacyjne_od_orzeczen_sadu_i_instancji_<year>_-_wg_wsa.xls", sheets IO/IF/IG).
# Columns: (year, chamber, official_disposed, official_granted, official_dismissed).
# "Merits" dispositions = granted + dismissed (excludes rejected / discontinued / other orders).
OFFICIAL_NSA_CASSATION: list[tuple[int, str, int, int, int]] = [
    (2018, "general", 6484, 1253, 5063),
    (2018, "financial", 5880, 1223, 4194),
    (2018, "commercial", 6533, 700, 3210),
    (2019, "general", 6496, 1387, 4835),
    (2019, "financial", 5666, 1206, 3998),
    (2019, "commercial", 4213, 872, 2888),
    (2020, "general", 5763, 1295, 4342),
    (2020, "financial", 4223, 900, 2988),
    (2020, "commercial", 2595, 482, 1859),
    (2021, "general", 5399, 1199, 3860),
    (2021, "financial", 4518, 1038, 3287),
    (2021, "commercial", 2995, 608, 2142),
    (2022, "general", 6546, 1434, 4882),
    (2022, "financial", 5935, 1251, 4324),
    (2022, "commercial", 3619, 583, 2553),
    (2023, "general", 8432, 1798, 6347),
    (2023, "financial", 6837, 1382, 4684),
    (2023, "commercial", 5140, 760, 3895),
    (2024, "general", 10856, 1869, 8036),
    (2024, "financial", 5830, 1255, 4076),
    (2024, "commercial", 4657, 756, 3412),
]

# Official annual WSA SA + SAB dispositions from https://www.nsa.gov.pl/dokumenty/statystyki-wsa/
# (files "ruch_spraw_wsa_<year>.xls", sheet "za 12 miesiecy", row "Ogolem" for SA and SAB).
# Columns: (year, sa_hearing, sa_incamera_judgment, sab_hearing, sab_incamera_judgment).
# Hearing dispositions include a small share of orders, so their sum with in-camera judgments is
# a close upper bound on the official count of first-instance WSA judgments.
OFFICIAL_WSA_JUDGMENTS: list[tuple[int, int, int, int, int]] = [
    (2018, 40637, 8666, 956, 2942),
    (2019, 39316, 8182, 617, 4356),
    (2020, 20436, 21995, 132, 4906),
    (2021, 7261, 41579, 31, 7824),
    (2022, 19277, 29587, 20, 7393),
    (2023, 27752, 23925, 35, 4662),
    (2024, 28409, 18646, 35, 5532),
]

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


def coverage_wsa(appeal_share: pd.DataFrame) -> pd.DataFrame:
    """Compare first-instance WSA judgments in the source against official NSA statistics."""
    by_year = appeal_share.set_index("year of the WSA judgment")["WSA judgments in the source"]
    rows = []
    for year, sa_hear, sa_in, sab_hear, sab_in in OFFICIAL_WSA_JUDGMENTS:
        official = sa_hear + sa_in + sab_hear + sab_in
        source = int(by_year.get(year, 0))
        rows.append((year, official, source, source / official if official else float("nan")))
    table = pd.DataFrame(
        rows,
        columns=[
            "year",
            "official WSA dispositions (SA + SAB)",
            "WSA judgments in source",
            "coverage",
        ],
    )
    total_off = int(table["official WSA dispositions (SA + SAB)"].sum())
    total_src = int(table["WSA judgments in source"].sum())
    summary = pd.DataFrame(
        [("2018–2024", total_off, total_src, total_src / total_off)],
        columns=table.columns,
    )
    table["year"] = table["year"].astype(str)
    return pd.concat([table, summary], ignore_index=True)


def coverage_nsa(pairs: pd.DataFrame) -> pd.DataFrame:
    """Compare NSA cassation judgments in the source against official statistics per chamber."""
    df = pairs.copy()
    df["nsa_year"] = pd.to_datetime(df["nsa_date"]).dt.year
    merits = df[df["nsa_outcome"].isin(["dismissed", "granted", "mixed"])]
    labelled = df[df["label"].notna()]
    rows = []
    for year, chamber, _disposed, off_granted, off_dismissed in OFFICIAL_NSA_CASSATION:
        off_merits = off_granted + off_dismissed
        part = merits[(merits["nsa_year"] == year) & (merits["nsa_chamber"] == chamber)]
        lab = labelled[(labelled["nsa_year"] == year) & (labelled["nsa_chamber"] == chamber)]
        src_merits = len(part)
        src_granted_share = float(lab["label"].mean()) if len(lab) else float("nan")
        rows.append(
            (
                str(year),
                chamber,
                off_merits,
                src_merits,
                src_merits / off_merits if off_merits else float("nan"),
                off_granted / off_merits if off_merits else float("nan"),
                src_granted_share,
            )
        )
    table = pd.DataFrame(
        rows,
        columns=[
            "year",
            "chamber",
            "official merits",
            "source merits",
            "coverage",
            "official granted share",
            "source granted share",
        ],
    )
    years = {r[0] for r in OFFICIAL_NSA_CASSATION}
    all_lab = labelled[labelled["nsa_year"].isin(years)]
    tot_off_merits = sum(r[3] + r[4] for r in OFFICIAL_NSA_CASSATION)
    tot_off_granted = sum(r[3] for r in OFFICIAL_NSA_CASSATION)
    tot_src_merits = int(table["source merits"].sum())
    tot_src_granted_share = float(all_lab["label"].mean()) if len(all_lab) else float("nan")
    summary = pd.DataFrame(
        [
            (
                "2018–2024",
                "all",
                tot_off_merits,
                tot_src_merits,
                tot_src_merits / tot_off_merits if tot_off_merits else float("nan"),
                tot_off_granted / tot_off_merits if tot_off_merits else float("nan"),
                tot_src_granted_share,
            )
        ],
        columns=table.columns,
    )
    return pd.concat([table, summary], ignore_index=True)


def no_wsa_link_breakdown(pairs: pd.DataFrame) -> pd.DataFrame:
    """Break down NSA cassation judgments without a linked WSA judgment by period and chamber."""
    unlinked = pairs[pairs["status"] == "no_wsa_link"].copy()
    year = pd.to_datetime(unlinked["nsa_date"]).dt.year
    unlinked["period"] = pd.cut(
        year,
        bins=[0, 2010, 2017, 2020, 9999],
        labels=["2004–2010", "2011–2017", "2018–2020", "2021–2025"],
    )
    rows = []
    for (period, chamber), part in unlinked.groupby(["period", "nsa_chamber"], observed=True):
        lab = part["label"].dropna().astype(int)
        rows.append(
            (
                str(period),
                str(chamber),
                len(part),
                len(lab),
                int(lab.sum()),
                float(lab.mean()) if len(lab) else float("nan"),
            )
        )
    all_lab = unlinked["label"].dropna().astype(int)
    rows.append(
        (
            "all years",
            "all",
            len(unlinked),
            len(all_lab),
            int(all_lab.sum()),
            float(all_lab.mean()) if len(all_lab) else float("nan"),
        )
    )
    return pd.DataFrame(
        rows,
        columns=[
            "period",
            "chamber",
            "judgments",
            "with a binary label",
            "granted",
            "granted share",
        ],
    )


def eda_chamber_decision(labelled: pd.DataFrame) -> pd.DataFrame:
    """Granted share by NSA chamber and whether the WSA dismissed the complaint."""
    table = eda.granted_by(labelled, ["nsa_chamber", "wsa_complaint_dismissed"]).reset_index()
    table["wsa_complaint_dismissed"] = [
        "complaint dismissed" if bool(v) else "complaint granted / other"
        for v in table["wsa_complaint_dismissed"]
    ]
    return table.rename(
        columns={
            "nsa_chamber": "NSA chamber",
            "wsa_complaint_dismissed": "WSA ruling",
            "n": "rows",
            "share": "granted share",
        }
    )[["NSA chamber", "WSA ruling", "rows", "granted", "granted share"]]


def eda_court(labelled: pd.DataFrame) -> pd.DataFrame:
    """Granted share by voivodeship administrative court, sorted descending."""
    table = eda.granted_by(labelled, "wsa_court_short").sort_values("share", ascending=False)
    return table.reset_index().rename(
        columns={"wsa_court_short": "WSA court", "n": "rows", "share": "granted share"}
    )[["WSA court", "rows", "granted", "granted share"]]


def eda_case_code(labelled: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Granted share for the most frequent first-instance subject codes."""
    table = eda.granted_by(labelled, "wsa_case_code", top=top).sort_values("share", ascending=False)
    return table.reset_index().rename(
        columns={"wsa_case_code": "subject code", "n": "rows", "share": "granted share"}
    )[["subject code", "rows", "granted", "granted share"]]


def eda_reasons_quantile(labelled: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    """Granted share across quantile bins of statement-of-reasons character length."""
    table = eda.granted_by_quantile(labelled, "wsa_reasons_chars", bins=bins).reset_index()
    table["wsa_reasons_chars"] = [
        f"{int(round(iv.left)):,}–{int(round(iv.right)):,}" for iv in table["wsa_reasons_chars"]
    ]
    return table.rename(
        columns={
            "wsa_reasons_chars": "reasons length (chars)",
            "n": "rows",
            "share": "granted share",
        }
    )[["reasons length (chars)", "rows", "granted", "granted share"]]


def build_figures(dataset: pd.DataFrame, figures_dir: Path = config.FIGURES_DIR) -> list[Path]:
    """Generate and save the figures referenced by the data report."""
    import matplotlib.pyplot as plt

    lab = eda.labelled(eda.add_features(dataset))
    baseline = float(lab["label"].mean())
    saved: list[Path] = []

    fig = eda.plot_by_year(lab, "Labelled rows and granted share by year of the WSA judgment")
    saved.append(eda.save_figure(fig, "eda-by-year", figures=figures_dir))
    plt.close(fig)

    by_ch_dec = eda.granted_by(lab, ["nsa_chamber", "wsa_complaint_dismissed"])
    by_ch_dec.index = pd.Index(
        [f"{ch} / {'WSA dismissed' if dis else 'WSA granted/other'}" for ch, dis in by_ch_dec.index]
    )
    by_ch_dec = by_ch_dec.sort_values("share", ascending=False)
    fig = eda.plot_granted(
        by_ch_dec, "Granted share by NSA chamber and WSA ruling", baseline=baseline
    )
    saved.append(eda.save_figure(fig, "eda-by-chamber-decision", figures=figures_dir))
    plt.close(fig)

    by_court = eda.granted_by(lab, "wsa_court_short").sort_values("share", ascending=False)
    fig = eda.plot_granted(by_court, "Granted share by voivodeship court", baseline=baseline)
    saved.append(eda.save_figure(fig, "eda-by-court", figures=figures_dir))
    plt.close(fig)

    fig = eda.plot_distribution(
        lab, "wsa_reasons_chars", "Length of the WSA statement of reasons, by outcome"
    )
    saved.append(eda.save_figure(fig, "eda-reasons-length", figures=figures_dir))
    plt.close(fig)

    return saved


# --- Markdown ----------------------------------------------------------------


def _cell(value: Any, column: str) -> str:
    if value is None or value is pd.NA or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, float):
        if "share" in column or "coverage" in column or column == "missing":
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
    dataset = eda.load_dataset(dataset_path)
    lab = eda.labelled(eda.add_features(dataset))
    paired_ids = pairs.loc[pairs["status"] == "paired", "nsa_judgment_id"]
    appeal_share = appeal_share_by_year(judgments, dataset)
    return {
        "source-scope": source_scope(judgments),
        "record-flow": record_flow(len(judgments), pairs, [tuple(s) for s in sidecar["flow"]]),
        "appeal-share-by-year": appeal_share,
        "coverage-wsa": coverage_wsa(appeal_share),
        "coverage-nsa": coverage_nsa(pairs),
        "decision-effects": decision_effects(pairs, dataset),
        "pairing-check": pairing_check(pairs, read_sentences(raw_dir, paired_ids)),
        "outcomes": outcomes(pairs, dataset),
        "splits": splits(sidecar),
        "eda-chamber-decision": eda_chamber_decision(lab),
        "eda-court": eda_court(lab),
        "eda-case-code": eda_case_code(lab),
        "eda-reasons-quantile": eda_reasons_quantile(lab),
        "no-wsa-link": no_wsa_link_breakdown(pairs),
        "data-dictionary": data_dictionary(sidecar),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nsa-report", description="Generate the tables and figures of the data report."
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
    parser.add_argument(
        "--figures", type=Path, default=config.FIGURES_DIR, help="directory for the PNG figures"
    )
    parser.add_argument("--no-figures", action="store_true", help="skip generating PNG figures")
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
    if not args.no_figures:
        saved = build_figures(eda.load_dataset(dataset_path), figures_dir=args.figures)
        log.info("wrote %d figures to %s", len(saved), args.figures)
    if args.report.exists():
        absent = update_report(args.report, tables)
        log.info("updated %s%s", args.report, f"; no markers for {absent}" if absent else "")
    else:
        log.warning("%s not found, tables were not inserted", args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())

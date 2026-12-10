"""Pair NSA cassation judgments with the WSA judgment they review and label the outcome.

A cassation judgment is a judgment (``Wyrok NSA``) of the Supreme Administrative
Court with an ``OSK``, ``FSK`` or ``GSK`` docket number. Its
``related_docket_numbers`` field lists other rulings in the same case together
with their ``judgment_id``, so the judgment under review is found by identifier,
not by parsing text. The outcome comes from the ``decision`` field
(see :mod:`nsa_cassation.data.labels`).

Every cassation judgment gets exactly one ``status``; only ``paired`` rows go on
to the dataset. Checked in this order:

- ``no_wsa_link``           no WSA judgment among the related rulings
- ``several_wsa_links``     more than one: the field holds the whole history of
                            the case and does not say which judgment is under review
- ``wsa_not_in_source``     the linked judgment is not in the source
- ``wsa_not_earlier``       the linked judgment is not older than the NSA judgment
- ``same_wsa_conflict``     several NSA judgments review the same WSA judgment
                            and their outcomes differ
- ``same_wsa_duplicate``    several NSA judgments review the same WSA judgment
                            with the same outcome; the earliest one is kept as
                            ``paired``, the others get this status
- ``paired``

Output:

- ``$DATA_DIR/interim/pairs.parquet``   one row per cassation judgment
- ``results/pairing-flow.csv``          number of records after every step
- ``results/decision-outcomes.csv``     every distinct ``decision`` text with the
                                        outcome assigned to it and its frequency

Usage::

    nsa-pairs
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from nsa_cassation import config
from nsa_cassation.data.dockets import (
    CASSATION_REPERTORIES,
    FIRST_INSTANCE_REPERTORIES,
    repertory,
)
from nsa_cassation.data.download import META_NAME, file_index
from nsa_cassation.data.labels import OUTCOMES, binary_label, classify_decision, decision_text

log = logging.getLogger(__name__)

NSA_COURT = "Naczelny Sąd Administracyjny"
NSA_JUDGMENT = "Wyrok NSA"
WSA_JUDGMENT_PREFIX = "Wyrok WSA"

COLUMNS = [
    "judgment_id",
    "docket_number",
    "judgment_type",
    "judgment_date",
    "court_name",
    "related_docket_numbers",
    "decision",
]

STATUSES = (
    "no_wsa_link",
    "several_wsa_links",
    "wsa_not_in_source",
    "wsa_not_earlier",
    "same_wsa_conflict",
    "same_wsa_duplicate",
    "paired",
)


def read_source(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the columns needed for pairing.

    Returns the judgments (one row each, without the nested link column) and the
    links (one row per entry of ``related_docket_numbers``, with the
    ``judgment_id`` of the judgment that lists it as ``source_id``).
    """
    files = sorted((raw_dir / "data").glob("*.parquet"), key=lambda p: file_index(f"data/{p.name}"))
    if not files:
        raise RuntimeError(f"no parquet files in {raw_dir / 'data'}; run nsa-download first")
    judgments, links = [], []
    for path in files:
        table = pq.read_table(path, columns=COLUMNS)
        related = table["related_docket_numbers"].combine_chunks()
        flat = pc.list_flatten(related)
        source = pc.take(table["judgment_id"].combine_chunks(), pc.list_parent_indices(related))
        links.append(
            pa.table(
                {
                    "source_id": source,
                    "linked_id": pc.struct_field(flat, "judgment_id"),
                    "linked_type": pc.struct_field(flat, "judgment_type"),
                }
            ).to_pandas()
        )
        judgments.append(table.drop_columns(["related_docket_numbers"]).to_pandas())
        log.debug("%s: %d judgments", path.name, table.num_rows)
    df = pd.concat(judgments, ignore_index=True)
    # Dates are midnights in Europe/Warsaw; keep the calendar day.
    df["judgment_date"] = df["judgment_date"].dt.tz_localize(None).dt.normalize()
    return df, pd.concat(links, ignore_index=True)


def select_cassation_judgments(judgments: pd.DataFrame) -> pd.DataFrame:
    """NSA judgments with a cassation docket number, with chamber and outcome columns."""
    nsa = judgments[
        (judgments["court_name"] == NSA_COURT) & (judgments["judgment_type"] == NSA_JUDGMENT)
    ]
    rep = nsa["docket_number"].map(repertory)
    cassation = nsa[rep.isin(CASSATION_REPERTORIES.keys())]
    text = cassation["decision"].map(decision_text)
    outcome = text.map(classify_decision)
    return pd.DataFrame(
        {
            "nsa_judgment_id": cassation["judgment_id"],
            "nsa_docket_number": cassation["docket_number"],
            "nsa_date": cassation["judgment_date"],
            "nsa_chamber": rep[cassation.index].map(CASSATION_REPERTORIES),
            "nsa_decision": text,
            "nsa_outcome": outcome,
            "label": outcome.map(binary_label).astype("Int8"),
        }
    ).reset_index(drop=True)


def pair(cassation: pd.DataFrame, links: pd.DataFrame, judgments: pd.DataFrame) -> pd.DataFrame:
    """Attach the reviewed WSA judgment and a ``status`` to every cassation judgment."""
    wsa_links = links[
        links["source_id"].isin(cassation["nsa_judgment_id"])
        & links["linked_type"].fillna("").str.startswith(WSA_JUDGMENT_PREFIX)
    ].drop_duplicates(["source_id", "linked_id"])
    n_links = wsa_links.groupby("source_id").size()
    single = wsa_links[wsa_links["source_id"].map(n_links) == 1].set_index("source_id")["linked_id"]

    df = cassation.copy()
    df["n_wsa_links"] = df["nsa_judgment_id"].map(n_links).fillna(0).astype("int16")
    df["wsa_judgment_id"] = df["nsa_judgment_id"].map(single)

    wsa = judgments.set_index("judgment_id")
    wsa = wsa[wsa["judgment_type"].str.startswith(WSA_JUDGMENT_PREFIX)]
    known = df["wsa_judgment_id"].isin(wsa.index)
    target = wsa.reindex(df["wsa_judgment_id"].where(known))
    df["wsa_docket_number"] = target["docket_number"].to_numpy()
    df["wsa_date"] = target["judgment_date"].to_numpy()
    df["wsa_court"] = target["court_name"].to_numpy()
    df["wsa_repertory"] = df["wsa_docket_number"].map(repertory, na_action="ignore")

    status = pd.Series("paired", index=df.index)
    status[df["n_wsa_links"] == 0] = "no_wsa_link"
    status[df["n_wsa_links"] > 1] = "several_wsa_links"
    in_source = known & df["wsa_repertory"].isin(FIRST_INSTANCE_REPERTORIES)
    status[(status == "paired") & ~in_source] = "wsa_not_in_source"
    status[(status == "paired") & ~(df["wsa_date"] < df["nsa_date"])] = "wsa_not_earlier"

    # Several NSA judgments on one WSA judgment: keep one if they agree, none otherwise.
    candidates = df[status == "paired"].sort_values(["nsa_date", "nsa_judgment_id"])
    by_wsa = candidates.groupby("wsa_judgment_id")["nsa_outcome"]
    shared = by_wsa.transform("size") > 1
    conflict = shared & (by_wsa.transform("nunique") > 1)
    duplicate = shared & ~conflict & candidates.duplicated("wsa_judgment_id", keep="first")
    status[conflict[conflict].index] = "same_wsa_conflict"
    status[duplicate[duplicate].index] = "same_wsa_duplicate"

    df["status"] = pd.Categorical(status, categories=STATUSES)
    return df


def check(pairs: pd.DataFrame) -> None:
    """Invariants of the pairs table; a violation is a bug, not a data problem."""
    paired = pairs[pairs["status"] == "paired"]
    assert pairs["nsa_judgment_id"].is_unique, "one row per cassation judgment"
    assert paired["wsa_judgment_id"].is_unique, "one cassation judgment per WSA judgment"
    assert paired["wsa_judgment_id"].notna().all()
    assert (paired["wsa_date"] < paired["nsa_date"]).all()
    assert paired["wsa_repertory"].isin(FIRST_INSTANCE_REPERTORIES).all()
    assert pairs["nsa_outcome"].isin(OUTCOMES).all()
    assert (pairs["label"].notna() == pairs["nsa_outcome"].isin(["granted", "dismissed"])).all()


def flow_table(judgments: pd.DataFrame, pairs: pd.DataFrame, revision: str) -> pd.DataFrame:
    """Number of records after every step, for the report's record-flow table."""
    nsa = judgments["court_name"] == NSA_COURT
    paired = pairs[pairs["status"] == "paired"]
    rows = [
        ("source", "records in the source", len(judgments)),
        ("source", "NSA rulings", int(nsa.sum())),
        ("source", "NSA judgments", int((nsa & (judgments["judgment_type"] == NSA_JUDGMENT)).sum())),
        ("source", "NSA cassation judgments (OSK, FSK, GSK)", len(pairs)),
    ]
    rows += [("status", s, int((pairs["status"] == s).sum())) for s in STATUSES]
    rows += [("paired by outcome", o, int((paired["nsa_outcome"] == o).sum())) for o in OUTCOMES]
    rows.append(("paired", "with a binary label", int(paired["label"].notna().sum())))
    flow = pd.DataFrame(rows, columns=["group", "step", "records"])
    flow["source_revision"] = revision
    return flow


def decision_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """Every distinct ``decision`` text with its outcome and frequency."""
    return (
        pairs.groupby(["nsa_decision", "nsa_outcome"], observed=True)
        .size()
        .rename("judgments")
        .reset_index()
        .sort_values(["judgments", "nsa_decision"], ascending=[False, True])
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nsa-pairs",
        description="Pair NSA cassation judgments with the WSA judgment they review.",
    )
    parser.add_argument(
        "--raw", type=Path, default=config.NSA_RAW_DIR, help="directory written by nsa-download"
    )
    parser.add_argument("--out", type=Path, default=config.PAIRS_PATH, help="output parquet file")
    parser.add_argument(
        "--results", type=Path, default=config.RESULTS_DIR, help="directory for the CSV tables"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )
    try:
        meta = json.loads((args.raw / META_NAME).read_text(encoding="utf-8"))
        if not meta.get("complete"):
            raise RuntimeError(f"the download in {args.raw} is not complete; run nsa-download")
        judgments, links = read_source(args.raw)
    except (RuntimeError, FileNotFoundError) as exc:
        log.error("%s", exc)
        return 1
    log.info("%d judgments, %d links", len(judgments), len(links))
    if len(judgments) != meta["total_rows"]:
        log.error("read %d records, _meta.json says %d", len(judgments), meta["total_rows"])
        return 1

    pairs = pair(select_cassation_judgments(judgments), links, judgments)
    check(pairs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(args.out, index=False)
    args.results.mkdir(parents=True, exist_ok=True)
    flow = flow_table(judgments, pairs, meta["revision"])
    flow.to_csv(args.results / "pairing-flow.csv", index=False, lineterminator="\n")
    decision_table(pairs).to_csv(
        args.results / "decision-outcomes.csv", index=False, lineterminator="\n"
    )
    log.info("wrote %s\n%s", args.out, flow[["group", "step", "records"]].to_string(index=False))
    labelled = pairs.loc[pairs["status"] == "paired", "label"].dropna()
    log.info("granted: %.2f%% of %d labelled pairs", labelled.mean() * 100, len(labelled))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Build the frozen modelling dataset: one row per WSA judgment reviewed by NSA.

Takes the usable pairs from ``nsa-pairs``, attaches the text and metadata of the
WSA judgment from the raw files and writes one parquet file whose name carries
the first 12 hex digits of its SHA-256, next to a JSON sidecar describing it.

Rows kept:

- pairs with ``status == "paired"``,
- whose NSA ruling decides the appeal on the merits (outcome ``dismissed``,
  ``granted`` or ``mixed``; ``label`` is empty for ``mixed``),
- whose WSA judgment has a written statement of reasons in the source.

Columns fall into three groups, listed in the sidecar:

- ``wsa_*``   the first-instance judgment, known on the day it was given: these
              are the model inputs. The source's ``finality`` and
              ``related_docket_numbers`` are left out on purpose, they are
              filled in after the appeal and would leak the outcome.
- ``nsa_*``   the cassation judgment: for analysis and validation only, never
              a model input.
- ``label``   1 if the appeal was granted, 0 if dismissed; and ``split``.

``split`` is assigned by the date of the WSA judgment, never at random:

- ``train``        before 2018-01-01
- ``validation``   2018-01-01 to 2018-12-31
- ``test``         2019-01-01 to 2020-06-30
- ``recent``       from 2020-07-01: the source ends on 2025-03-05 and an appeal
                   takes up to five years, so for these judgments only the
                   faster appeals are known yet. Not a representative sample;
                   keep it out of headline results.

Output:

- ``$DATA_DIR/processed/nsa-cassation-<hash>.parquet`` and ``.json``
- ``results/dataset-flow.csv``, ``results/dataset-columns.csv``

Usage::

    nsa-dataset
    nsa-dataset --verify     # check a copied file instead of building one
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from nsa_cassation import config
from nsa_cassation.data.download import META_NAME, file_index, sha256_of
from nsa_cassation.data.labels import decision_text

log = logging.getLogger(__name__)

MERIT_OUTCOMES = ("dismissed", "granted", "mixed")

# First day of each split, by date of the WSA judgment.
SPLIT_STARTS = {
    "train": None,
    "validation": "2018-01-01",
    "test": "2019-01-01",
    "recent": "2020-07-01",
}

# Source column -> dataset column, for the WSA judgment.
WSA_COLUMNS = {
    "judgment_id": "wsa_judgment_id",
    "submission_date": "wsa_submission_date",
    "judgment_type": "wsa_judgment_type",
    "judges": "wsa_judges",
    "presiding_judge": "wsa_presiding_judge",
    "judge_rapporteur": "wsa_judge_rapporteur",
    "case_type_description": "wsa_case_type",
    "keywords": "wsa_keywords",
    "challenged_authority": "wsa_challenged_authority",
    "decision": "wsa_decision",
    "extracted_legal_bases": "wsa_legal_bases",
    "thesis": "wsa_thesis",
    "sentence": "wsa_sentence",
    "reasons_for_judgment": "wsa_reasons",
    "dissenting_opinion": "wsa_dissenting_opinion",
}

_STRINGS = pa.list_(pa.string())
SCHEMA = pa.schema(
    [
        ("wsa_judgment_id", pa.string()),
        ("wsa_docket_number", pa.string()),
        ("wsa_date", pa.date32()),
        ("wsa_submission_date", pa.date32()),
        ("wsa_court", pa.string()),
        ("wsa_repertory", pa.string()),
        ("wsa_judgment_type", pa.string()),
        ("wsa_judges", _STRINGS),
        ("wsa_presiding_judge", pa.string()),
        ("wsa_judge_rapporteur", pa.string()),
        ("wsa_case_type", _STRINGS),
        ("wsa_keywords", _STRINGS),
        ("wsa_challenged_authority", pa.string()),
        ("wsa_decision", pa.string()),
        (
            "wsa_legal_bases",
            pa.list_(
                pa.struct(
                    [
                        ("link", pa.string()),
                        ("article", pa.string()),
                        ("journal", pa.string()),
                        ("law", pa.string()),
                    ]
                )
            ),
        ),
        ("wsa_thesis", pa.large_string()),
        ("wsa_sentence", pa.large_string()),
        ("wsa_reasons", pa.large_string()),
        ("wsa_dissenting_opinion", pa.large_string()),
        ("wsa_reasons_chars", pa.int32()),
        ("nsa_judgment_id", pa.string()),
        ("nsa_docket_number", pa.string()),
        ("nsa_date", pa.date32()),
        ("nsa_chamber", pa.string()),
        ("nsa_decision", pa.string()),
        ("nsa_outcome", pa.string()),
        ("label", pa.int8()),
        ("split", pa.string()),
    ]
)
INPUT_COLUMNS = [name for name in SCHEMA.names if name.startswith("wsa_")]
OUTCOME_COLUMNS = [name for name in SCHEMA.names if name.startswith("nsa_")] + ["label"]
# From pairs.parquet; the rest of the wsa_* columns come from the raw files.
PAIR_COLUMNS = [
    "wsa_judgment_id",
    "wsa_docket_number",
    "wsa_date",
    "wsa_court",
    "wsa_repertory",
    "nsa_judgment_id",
    "nsa_docket_number",
    "nsa_date",
    "nsa_chamber",
    "nsa_decision",
    "nsa_outcome",
    "label",
]


def assign_split(wsa_date: pd.Series) -> pd.Series:
    """Split name for each WSA judgment date."""
    split = pd.Series("train", index=wsa_date.index)
    for name, start in SPLIT_STARTS.items():
        if start is not None:
            split[wsa_date >= pd.Timestamp(start)] = name
    return split


def select_pairs(pairs: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Usable pairs with a ruling on the merits, and the record flow so far."""
    paired = pairs[pairs["status"] == "paired"]
    merits = paired[paired["nsa_outcome"].isin(MERIT_OUTCOMES)]
    flow = [
        ("NSA cassation judgments", len(pairs)),
        ("paired with a WSA judgment", len(paired)),
        ("NSA ruling decides the appeal on the merits", len(merits)),
    ]
    selected = merits[PAIR_COLUMNS].copy()
    selected["split"] = assign_split(selected["wsa_date"])
    return selected, flow


def _to_day(column: pa.ChunkedArray) -> pa.ChunkedArray:
    """Calendar day of a timestamp stored as midnight in Europe/Warsaw."""
    return pc.local_timestamp(column).cast(pa.date32())


def build_chunk(raw: pa.Table, pairs: pd.DataFrame) -> pa.Table:
    """Dataset rows for the WSA judgments of one raw file, in the file's order.

    ``raw`` holds the source columns named in ``WSA_COLUMNS`` for judgments that
    are in ``pairs``. Judgments without a statement of reasons are dropped.
    """
    reasons_chars = pc.utf8_length(pc.utf8_trim_whitespace(raw["reasons_for_judgment"]))
    keep = pc.fill_null(pc.greater(reasons_chars, 0), False)
    raw = raw.append_column("wsa_reasons_chars", reasons_chars.cast(pa.int32())).filter(keep)

    columns: dict[str, Any] = {"wsa_reasons_chars": raw["wsa_reasons_chars"]}
    for source, name in WSA_COLUMNS.items():
        columns[name] = raw[source]
    columns["wsa_submission_date"] = _to_day(raw["submission_date"])
    columns["wsa_decision"] = pa.array(
        [decision_text(d) or None for d in raw["decision"].to_pylist()], pa.string()
    )

    by_id = pairs.set_index("wsa_judgment_id").reindex(raw["judgment_id"].to_pylist())
    for name in PAIR_COLUMNS[1:] + ["split"]:
        columns[name] = pa.Array.from_pandas(by_id[name], type=SCHEMA.field(name).type)
    return pa.table({name: columns[name] for name in SCHEMA.names}).cast(SCHEMA)


def filled(column: pa.ChunkedArray) -> int:
    """Number of values that are neither null nor an empty string or list."""
    if pa.types.is_list(column.type):
        lengths = pc.list_value_length(column)
    elif pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        lengths = pc.utf8_length(pc.utf8_trim_whitespace(column))
    else:
        return len(column) - column.null_count
    return pc.sum(pc.greater(pc.fill_null(lengths, 0), 0)).as_py() or 0


def write_dataset(raw_dir: Path, pairs: pd.DataFrame, tmp_path: Path) -> tuple[int, dict[str, int]]:
    """Stream the raw files into ``tmp_path``; returns WSA records found and fill counts."""
    files = sorted((raw_dir / "data").glob("*.parquet"), key=lambda p: file_index(f"data/{p.name}"))
    wanted = pa.array(pairs["wsa_judgment_id"], pa.string())
    found = 0
    counts = dict.fromkeys(SCHEMA.names, 0)
    with pq.ParquetWriter(tmp_path, SCHEMA, compression="zstd") as writer:
        for number, path in enumerate(files, start=1):
            raw = pq.read_table(
                path, columns=list(WSA_COLUMNS), filters=[("judgment_id", "in", wanted)]
            )
            found += raw.num_rows
            chunk = build_chunk(raw, pairs)
            for name in SCHEMA.names:
                counts[name] += filled(chunk[name])
            writer.write_table(chunk)
            log.info("[%d/%d] %s: %d rows", number, len(files), path.name, chunk.num_rows)
    return found, counts


def check(dataset: pd.DataFrame) -> None:
    """Invariants of the dataset; a violation is a bug, not a data problem."""
    assert dataset["wsa_judgment_id"].is_unique, "one row per WSA judgment"
    assert dataset["nsa_judgment_id"].is_unique, "one row per NSA judgment"
    assert (dataset["wsa_date"] < dataset["nsa_date"]).all()
    assert (dataset["wsa_reasons_chars"] > 0).all()
    assert dataset["nsa_outcome"].isin(MERIT_OUTCOMES).all()
    expected = dataset["nsa_outcome"].map({"granted": 1, "dismissed": 0}).astype("Int8")
    assert dataset["label"].astype("Int8").equals(expected), "label follows nsa_outcome"
    assert (dataset["split"] == assign_split(pd.to_datetime(dataset["wsa_date"]))).all()


def split_summary(dataset: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows, date range and label distribution of every split."""
    rows = []
    for name in SPLIT_STARTS:
        part = dataset[dataset["split"] == name]
        labelled = part["label"].dropna()
        rows.append(
            {
                "split": name,
                "rows": len(part),
                "wsa_date_min": str(part["wsa_date"].min()),
                "wsa_date_max": str(part["wsa_date"].max()),
                "labelled": len(labelled),
                "granted": int(labelled.sum()),
                "granted_share": round(float(labelled.mean()), 4) if len(labelled) else None,
            }
        )
    return rows


def git_commit() -> str | None:
    """Commit the dataset was built from, with ``-dirty`` if the tree had changes."""
    try:
        run = lambda *a: subprocess.run(  # noqa: E731
            ["git", *a], cwd=config.REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        return run("rev-parse", "HEAD") + ("-dirty" if run("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def build(raw_dir: Path, pairs_path: Path, out_dir: Path, results_dir: Path) -> Path:
    """Build the dataset and its sidecar; returns the path of the parquet file."""
    meta = json.loads((raw_dir / META_NAME).read_text(encoding="utf-8"))
    if not meta.get("complete"):
        raise RuntimeError(f"the download in {raw_dir} is not complete; run nsa-download")
    if not pairs_path.exists():
        raise RuntimeError(f"{pairs_path} not found; run nsa-pairs first")
    pairs, flow = select_pairs(pd.read_parquet(pairs_path))

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_dir / f"{config.DATASET_NAME}.parquet.part"
    found, counts = write_dataset(raw_dir, pairs, tmp_path)
    if found != len(pairs):
        raise RuntimeError(f"{len(pairs)} WSA judgments expected in the raw files, {found} found")

    light = [c for c in SCHEMA.names if not pa.types.is_large_string(SCHEMA.field(c).type)]
    dataset = pd.read_parquet(tmp_path, columns=light)
    check(dataset)
    rows = len(dataset)
    flow += [
        ("WSA judgment has a statement of reasons", rows),
        ("with a binary label", int(dataset["label"].notna().sum())),
    ]

    digest = sha256_of(tmp_path)
    stem = f"{config.DATASET_NAME}-{digest[:12]}"
    path = out_dir / f"{stem}.parquet"
    tmp_path.replace(path)

    column_table = pd.DataFrame(
        {
            "column": SCHEMA.names,
            "role": [
                "input" if c in INPUT_COLUMNS else "outcome" if c in OUTCOME_COLUMNS else "split"
                for c in SCHEMA.names
            ],
            "type": [str(SCHEMA.field(c).type) for c in SCHEMA.names],
            "filled": [counts[c] for c in SCHEMA.names],
            "filled_share": [round(counts[c] / rows, 4) for c in SCHEMA.names],
        }
    )
    flow_table = pd.DataFrame(flow, columns=["step", "records"])
    sidecar = {
        "file": path.name,
        "sha256": digest,
        "bytes": path.stat().st_size,
        "rows": rows,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": {"repo_id": meta["repo_id"], "revision": meta["revision"]},
        "pairs_sha256": sha256_of(pairs_path),
        "code_commit": git_commit(),
        "pyarrow": pa.__version__,
        "one_row": "a WSA judgment whose cassation appeal NSA decided on the merits",
        "input_columns": INPUT_COLUMNS,
        "outcome_columns": OUTCOME_COLUMNS,
        "label": "1 = appeal granted, 0 = dismissed, null = mixed outcome",
        "split_rule": {"by": "wsa_date", "first_day": SPLIT_STARTS},
        "flow": flow,
        "splits": split_summary(dataset),
        "outcomes": dataset["nsa_outcome"].value_counts().to_dict(),
        "columns": column_table.to_dict(orient="records"),
    }
    (out_dir / f"{stem}.json").write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    for name, table in (("dataset-flow", flow_table), ("dataset-columns", column_table)):
        table.assign(dataset_sha256=digest).to_csv(
            results_dir / f"{name}.csv", index=False, lineterminator="\n"
        )
    log.info("wrote %s (%.2f GB)\n%s", path, path.stat().st_size / 1e9, flow_table.to_string(index=False))
    log.info("splits\n%s", pd.DataFrame(sidecar["splits"]).to_string(index=False))
    if not digest.startswith(config.DATASET_VERSION):
        log.warning(
            "this is a new dataset version: set DATASET_VERSION = %r in config.py, update "
            "docs/decisions.md and share the new files with the team",
            digest[:12],
        )
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nsa-dataset", description="Build the frozen modelling dataset."
    )
    parser.add_argument(
        "--raw", type=Path, default=config.NSA_RAW_DIR, help="directory written by nsa-download"
    )
    parser.add_argument(
        "--pairs", type=Path, default=config.PAIRS_PATH, help="file written by nsa-pairs"
    )
    parser.add_argument("--out", type=Path, default=config.PROCESSED_DIR, help="output directory")
    parser.add_argument(
        "--results", type=Path, default=config.RESULTS_DIR, help="directory for the CSV tables"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="do not build; check that the dataset in --out is intact and is the pinned version",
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
        if args.verify:
            from nsa_cassation import eda

            path = eda.find_dataset(args.out)
            log.info("%s is intact, SHA-256 %s", path, eda.verify_dataset(path))
            return 0
        build(args.raw, args.pairs, args.out, args.results)
    except (RuntimeError, FileNotFoundError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

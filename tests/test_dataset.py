import json
from datetime import date

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nsa_cassation.data.dataset import (
    INPUT_COLUMNS,
    OUTCOME_COLUMNS,
    SCHEMA,
    WSA_COLUMNS,
    assign_split,
    build,
    select_pairs,
)

WARSAW = pa.timestamp("ms", tz="Europe/Warsaw")
LEGAL_BASES = pa.list_(
    pa.struct(
        [
            ("link", pa.string()),
            ("article", pa.string()),
            ("journal", pa.string()),
            ("law", pa.string()),
        ]
    )
)
RAW_SCHEMA = pa.schema(
    [
        ("judgment_id", pa.string()),
        ("submission_date", WARSAW),
        ("judgment_type", pa.string()),
        ("judges", pa.list_(pa.string())),
        ("presiding_judge", pa.string()),
        ("judge_rapporteur", pa.string()),
        ("case_type_description", pa.list_(pa.string())),
        ("keywords", pa.list_(pa.string())),
        ("challenged_authority", pa.string()),
        ("decision", pa.list_(pa.string())),
        ("extracted_legal_bases", LEGAL_BASES),
        ("thesis", pa.large_string()),
        ("sentence", pa.large_string()),
        ("reasons_for_judgment", pa.large_string()),
        ("dissenting_opinion", pa.large_string()),
        # present in the source, must never reach the dataset
        ("finality", pa.string()),
        ("full_text", pa.large_string()),
    ]
)


def raw_row(jid, reasons, submitted="2017-01-10"):
    return {
        "judgment_id": jid,
        # midnight in Warsaw is still the previous day in UTC
        "submission_date": pd.Timestamp(submitted, tz="Europe/Warsaw"),
        "judgment_type": "Wyrok WSA w Warszawie",
        "judges": ["Anna Nowak", "Jan Kowalski"],
        "presiding_judge": "Anna Nowak",
        "judge_rapporteur": "Jan Kowalski",
        "case_type_description": ["6115 Podatki od nieruchomości"],
        "keywords": None,
        "challenged_authority": "Samorządowe Kolegium Odwoławcze",
        "decision": ["Oddalono  skargę"],
        "extracted_legal_bases": [
            {"link": None, "article": "art. 151", "journal": "Dz.U.", "law": "ppsa"}
        ],
        "thesis": None,
        "sentence": f"sentencja {jid}",
        "reasons_for_judgment": reasons,
        "dissenting_opinion": None,
        "finality": "orzeczenie prawomocne",
        "full_text": "SENTENCJA ... UZASADNIENIE ...",
    }


def pair_row(n, wsa_date, outcome, status="paired"):
    return {
        "nsa_judgment_id": f"n{n}",
        "nsa_docket_number": f"I OSK {n}/21",
        "nsa_date": pd.Timestamp("2024-06-01"),
        "nsa_chamber": "general",
        "nsa_decision": "tekst",
        "nsa_outcome": outcome,
        "label": {"granted": 1, "dismissed": 0}.get(outcome),
        "n_wsa_links": 1,
        "wsa_judgment_id": f"w{n}" if status == "paired" else None,
        "wsa_docket_number": f"II SA/Wa {n}/17",
        "wsa_date": pd.Timestamp(wsa_date),
        "wsa_court": "Wojewódzki Sąd Administracyjny w Warszawie",
        "wsa_repertory": "SA",
        "status": status,
    }


@pytest.fixture
def pairs():
    df = pd.DataFrame(
        [
            pair_row(1, "2017-12-31", "dismissed"),
            pair_row(2, "2018-01-01", "granted"),
            pair_row(3, "2019-05-05", "mixed"),
            pair_row(4, "2020-07-01", "dismissed"),
            pair_row(5, "2017-03-03", "granted"),  # WSA judgment without reasons
            pair_row(6, "2017-03-03", "dismissed"),  # reasons are whitespace only
            pair_row(7, "2017-03-03", "other"),  # no ruling on the merits
            pair_row(8, "2017-03-03", "dismissed", status="several_wsa_links"),
        ]
    )
    df["label"] = df["label"].astype("Int8")
    return df


@pytest.fixture
def workspace(tmp_path, pairs):
    raw = tmp_path / "raw"
    (raw / "data").mkdir(parents=True)
    files = [
        [raw_row("w2", "uzasadnienie drugie"), raw_row("unrelated", "x"), raw_row("w5", None)],
        [
            raw_row("w1", "  uzasadnienie pierwsze\n"),
            raw_row("w3", "uzasadnienie trzecie"),
            raw_row("w4", "uzasadnienie czwarte"),
            raw_row("w6", "  \n "),
            raw_row("w7", "uzasadnienie siódme"),
        ],
    ]
    for number, rows in enumerate(files):
        table = pa.Table.from_pylist(rows, schema=RAW_SCHEMA)
        pq.write_table(table, raw / "data" / f"data_{number}.parquet")
    (raw / "_meta.json").write_text(
        json.dumps({"complete": True, "repo_id": "JuDDGES/pl-nsa", "revision": "abc"})
    )
    pairs_path = tmp_path / "pairs.parquet"
    pairs.to_parquet(pairs_path, index=False)
    return raw, pairs_path, tmp_path / "processed", tmp_path / "results"


def test_assign_split_boundaries():
    dates = pd.Series(
        pd.to_datetime(
            ["2004-01-06", "2017-12-31", "2018-01-01", "2018-12-31", "2019-01-01"]
            + ["2020-06-30", "2020-07-01", "2024-11-07"]
        )
    )
    assert assign_split(dates).tolist() == [
        "train",
        "train",
        "validation",
        "validation",
        "test",
        "test",
        "recent",
        "recent",
    ]


def test_select_pairs_keeps_paired_rulings_on_the_merits(pairs):
    selected, flow = select_pairs(pairs)
    assert sorted(selected["wsa_judgment_id"]) == ["w1", "w2", "w3", "w4", "w5", "w6"]
    assert [count for _, count in flow] == [8, 7, 6]


def test_build_writes_hashed_file_and_sidecar(workspace):
    raw, pairs_path, out, results = workspace
    path = build(raw, pairs_path, out, results)
    sidecar = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))

    assert path.name == f"nsa-cassation-{sidecar['sha256'][:12]}.parquet"
    assert sidecar["rows"] == 4
    assert sidecar["source"] == {"repo_id": "JuDDGES/pl-nsa", "revision": "abc"}
    assert [count for _, count in sidecar["flow"]] == [8, 7, 6, 4, 3]
    assert {s["split"]: s["rows"] for s in sidecar["splits"]} == {
        "train": 1,
        "validation": 1,
        "test": 1,
        "recent": 1,
    }
    assert not list(out.glob("*.part"))
    assert (results / "dataset-flow.csv").is_file()
    columns = pd.read_csv(results / "dataset-columns.csv").set_index("column")
    assert columns.loc["wsa_keywords", "filled"] == 0
    assert columns.loc["wsa_reasons", "filled"] == 4
    assert (columns["dataset_sha256"] == sidecar["sha256"]).all()


def test_build_rows_and_columns(workspace):
    raw, pairs_path, out, results = workspace
    table = pq.read_table(build(raw, pairs_path, out, results))
    assert table.schema.names == SCHEMA.names
    df = table.to_pandas().set_index("wsa_judgment_id")

    # raw file order, then row order: reproducible for a pinned source revision
    assert df.index.tolist() == ["w2", "w1", "w3", "w4"]
    assert df["split"].to_dict() == {
        "w2": "validation",
        "w1": "train",
        "w3": "test",
        "w4": "recent",
    }
    assert df.loc["w2", "label"] == 1 and df.loc["w1", "label"] == 0
    assert pd.isna(df.loc["w3", "label"])  # mixed outcome
    row = df.loc["w1"]
    assert row["wsa_reasons"] == "  uzasadnienie pierwsze\n"  # text is stored unchanged
    assert row["wsa_reasons_chars"] == len("uzasadnienie pierwsze")
    assert row["wsa_decision"] == "Oddalono skargę"
    assert row["wsa_submission_date"] == date(2017, 1, 10)
    assert row["wsa_date"] == date(2017, 12, 31)
    assert row["nsa_docket_number"] == "I OSK 1/21"
    assert list(row["wsa_judges"]) == ["Anna Nowak", "Jan Kowalski"]


def test_no_leaking_source_columns():
    assert "finality" not in WSA_COLUMNS
    assert "related_docket_numbers" not in WSA_COLUMNS
    assert "full_text" not in WSA_COLUMNS
    assert all(c.startswith("wsa_") for c in INPUT_COLUMNS)
    assert not set(INPUT_COLUMNS) & set(OUTCOME_COLUMNS)


def test_build_is_deterministic(workspace, tmp_path):
    raw, pairs_path, out, results = workspace
    first = build(raw, pairs_path, out, results)
    second = build(raw, pairs_path, tmp_path / "again", results)
    assert first.name == second.name


def test_build_fails_when_a_paired_judgment_is_missing_from_raw(workspace, pairs):
    raw, pairs_path, out, results = workspace
    extra = pd.concat([pairs, pd.DataFrame([pair_row(9, "2017-01-01", "dismissed")])])
    extra["label"] = extra["label"].astype("Int8")
    extra.to_parquet(pairs_path, index=False)
    with pytest.raises(RuntimeError, match="expected in the raw files"):
        build(raw, pairs_path, out, results)

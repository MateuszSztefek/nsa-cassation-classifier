import pandas as pd
import pytest

from nsa_cassation import report
from nsa_cassation.data.dataset import SCHEMA

NSA = "Naczelny Sąd Administracyjny"
WSA = "Wojewódzki Sąd Administracyjny w Warszawie"


def test_dictionary_describes_every_dataset_column():
    assert set(report.DICTIONARY) == set(SCHEMA.names)


def test_source_scope():
    judgments = pd.DataFrame(
        {
            "court_name": [WSA, WSA, WSA, NSA, NSA, "NSA oz. w Łodzi"],
            "judgment_type": [
                "Wyrok WSA w Warszawie",
                "Postanowienie WSA w Warszawie",
                "Wyrok WSA w Warszawie",
                "Wyrok NSA",
                "Uchwała NSA",
                "Wyrok NSA oz. w Łodzi",
            ],
            "judgment_date": pd.to_datetime(
                ["2004-01-01", "2010-01-01", "2020-01-01", "2005-01-01", "2006-01-01", "1999-01-01"]
            ),
        }
    )
    table = report.source_scope(judgments).set_index("court")
    wsa = table.loc["voivodeship administrative courts (WSA)"]
    assert wsa[["judgments", "orders", "all", "first year", "last year"]].tolist() == [
        2,
        1,
        3,
        2004,
        2020,
    ]
    assert table.loc["Supreme Administrative Court (NSA)", "other rulings"] == 1
    assert table.loc["all records", ["all", "first year", "last year"]].tolist() == [6, 1999, 2020]
    assert table.index[-1] == "all records"


def test_record_flow_is_consistent():
    statuses = (
        ["paired"] * 10
        + ["no_wsa_link"] * 4
        + ["several_wsa_links"] * 3
        + ["same_wsa_conflict"] * 2
        + ["same_wsa_duplicate"]
    )
    pairs = pd.DataFrame({"status": statuses})
    dataset_flow = [
        ("NSA cassation judgments", 20),
        ("paired with a WSA judgment", 10),
        ("NSA ruling decides the appeal on the merits", 9),
        ("WSA judgment has a statement of reasons", 7),
        ("with a binary label", 6),
    ]
    flow = report.record_flow(100, pairs, dataset_flow)
    assert flow["records"].tolist() == [100, 20, 16, 13, 13, 13, 11, 10, 9, 7, 6]
    assert flow["dropped"].tolist()[1:] == [80, 4, 3, 0, 0, 2, 1, 1, 2, 1]
    # every step: previous records minus dropped equals records
    assert (
        flow["records"].shift(1).iloc[1:] - flow["dropped"].iloc[1:] == flow["records"].iloc[1:]
    ).all()
    assert set(flow["selection by"]) == {"", "source", "team"}


def test_decision_effects_and_outcomes():
    pairs = pd.DataFrame(
        {
            "status": ["paired"] * 4 + ["several_wsa_links", "no_wsa_link", "no_wsa_link"],
            "nsa_outcome": [
                "granted",
                "dismissed",
                "mixed",
                "granted",
                "granted",
                "granted",
                "other",
            ],
            "label": pd.array([1, 0, None, 1, 1, 1, None], dtype="Int8"),
            "wsa_judgment_id": ["w1", "w2", "w3", "w4", None, None, None],
        }
    )
    dataset = pd.DataFrame(
        {
            "wsa_judgment_id": ["w1", "w2", "w3"],
            "wsa_repertory": ["SA", "SAB", "SA"],
            "nsa_outcome": ["granted", "dismissed", "mixed"],
            "label": pd.array([1, 0, None], dtype="Int8"),
        }
    )
    effects = report.decision_effects(pairs, dataset).set_index("group")
    assert effects.loc["Rows of the dataset"].tolist() == [2, 1, 0.5]
    assert effects.loc["Dropped: WSA judgment has no statement of reasons"].tolist() == [1, 1, 1.0]
    assert effects.loc["Dropped: NSA judgment lists no WSA judgment", "with a binary label"] == 1
    assert effects.loc["Kept: complaints against inaction (SAB)", "granted share"] == 0.0

    table = report.outcomes(pairs, dataset).set_index("outcome")
    assert table.loc["granted", ["cassation judgments", "rows of the dataset"]].tolist() == [4, 1]
    assert table.loc["other", "rows of the dataset"] == 0
    assert table["share"].sum() == pytest.approx(1)


def test_pairing_check_ignores_spacing_and_case():
    pairs = pd.DataFrame(
        {
            "status": ["paired", "paired", "no_wsa_link"],
            "nsa_judgment_id": ["n1", "n2", "n3"],
            "wsa_docket_number": ["II SA/Wa 12/20", "I SA/Gl 5/19", None],
        }
    )
    sentences = pd.Series(
        {"n1": "od wyroku WSA sygn. akt II  SA/WA 12/20 w sprawie", "n2": "sygn. akt I SA/GI 5/19"}
    )
    table = report.pairing_check(pairs, sentences)
    assert table["judgments"].tolist() == [2, 1, 1]
    assert table["share"].tolist() == [1.0, 0.5, 0.5]


def test_to_markdown_formats_numbers():
    table = pd.DataFrame(
        {
            "step": ["a|b", "c"],
            "records": [1234567, 5],
            "dropped": pd.array([None, 12], dtype="Int64"),
            "granted share": [0.21874, 0.5],
            "first year": [2004, 2025],
            "column": ["wsa_date", "label"],
        }
    )
    assert report.to_markdown(table).splitlines() == [
        "| step | records | dropped | granted share | first year | column |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        "| a\\|b | 1,234,567 |  | 21.9% | 2004 | `wsa_date` |",
        "| c | 5 | 12 | 50.0% | 2025 | `label` |",
    ]


def test_inject_and_update_report(tmp_path):
    text = "intro\n<!-- BEGIN table:t -->\nold\nrows\n<!-- END table:t -->\noutro\n"
    assert report.inject(text, "t", "new") == (
        "intro\n<!-- BEGIN table:t -->\nnew\n<!-- END table:t -->\noutro\n"
    )
    assert report.inject(report.inject(text, "t", "new"), "t", "new") == report.inject(
        text, "t", "new"
    )
    with pytest.raises(KeyError):
        report.inject(text, "missing", "x")

    path = tmp_path / "report.md"
    path.write_text(text, encoding="utf-8")
    tables = {"t": pd.DataFrame({"a": [1]}), "u": pd.DataFrame({"b": [2]})}
    assert report.update_report(path, tables) == ["u"]
    updated = path.read_text(encoding="utf-8")
    assert "| a |\n| ---: |\n| 1 |" in updated
    assert "results/report-t.csv" in updated and "old" not in updated
    assert updated.startswith("intro\n") and updated.endswith("outro\n")


def test_coverage_wsa_and_nsa():
    appeal_share = pd.DataFrame(
        {
            "year of the WSA judgment": [2018, 2019, 2020, 2021, 2022, 2023, 2024],
            "WSA judgments in the source": [51363, 50835, 45310, 54568, 54374, 53050, 49580],
        }
    )
    wsa = report.coverage_wsa(appeal_share)
    assert len(wsa) == 8
    assert wsa.iloc[-1]["year"] == "2018–2024"
    assert 0.90 < wsa.iloc[-1]["coverage"] < 1.00

    pairs = pd.DataFrame(
        {
            "nsa_date": pd.to_datetime(["2018-05-01", "2018-06-01", "2024-02-01", "2024-03-01"]),
            "nsa_chamber": ["general", "general", "financial", "financial"],
            "nsa_outcome": ["granted", "dismissed", "dismissed", "other"],
            "label": pd.array([1, 0, 0, None], dtype="Int8"),
            "status": ["paired", "no_wsa_link", "no_wsa_link", "no_wsa_link"],
        }
    )
    nsa = report.coverage_nsa(pairs)
    assert len(nsa) == len(report.OFFICIAL_NSA_CASSATION) + 1
    row_2018_gen = nsa[(nsa["year"] == "2018") & (nsa["chamber"] == "general")].iloc[0]
    assert row_2018_gen["source merits"] == 2
    assert row_2018_gen["source granted share"] == 0.5

    no_link = report.no_wsa_link_breakdown(pairs)
    assert no_link.iloc[-1]["period"] == "all years"
    assert no_link.iloc[-1]["judgments"] == 3
    assert no_link.iloc[-1]["with a binary label"] == 2
    assert no_link.iloc[-1]["granted"] == 0


def test_eda_tables_and_figures(tmp_path):
    import matplotlib

    matplotlib.use("Agg")

    n = 60
    wsa_dates = pd.date_range("2016-01-01", periods=n, freq="40D")
    df = pd.DataFrame(
        {
            "wsa_judgment_id": [f"w{i}" for i in range(n)],
            "wsa_date": wsa_dates,
            "wsa_submission_date": wsa_dates - pd.Timedelta(days=180),
            "wsa_court": ["Wojewódzki Sąd Administracyjny w Warszawie"] * 30
            + ["Wojewódzki Sąd Administracyjny we Wrocławiu"] * 30,
            "wsa_case_type": [["6115 Podatki od nieruchomości"], None] * 30,
            "wsa_decision": ["Oddalono skargę", "Uchylono decyzję"] * 30,
            "wsa_reasons_chars": [3_000 + i * 1_500 for i in range(n)],
            "nsa_judgment_id": [f"n{i}" for i in range(n)],
            "nsa_date": wsa_dates + pd.Timedelta(days=600),
            "nsa_chamber": ["general", "financial", "commercial"] * 20,
            "label": pd.array([i % 2 for i in range(n)], dtype="Int8"),
            "split": ["train", "validation", "test", "recent"] * 15,
        }
    )
    lab = report.eda.labelled(report.eda.add_features(df))

    ch_dec = report.eda_chamber_decision(lab)
    assert list(ch_dec.columns) == ["NSA chamber", "WSA ruling", "rows", "granted", "granted share"]
    assert len(report.eda_court(lab)) == 2
    assert len(report.eda_case_code(lab)) == 1
    assert len(report.eda_reasons_quantile(lab)) == 5

    saved = report.build_figures(df, figures_dir=tmp_path)
    assert len(saved) == 4
    for path in saved:
        assert path.read_bytes()[:4] == b"\x89PNG"

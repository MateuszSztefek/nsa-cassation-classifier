import hashlib
import json

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from nsa_cassation import config, eda


def dataset_frame(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    wsa_date = pd.Timestamp("2016-01-01") + pd.to_timedelta(rng.integers(0, 2500, n), unit="D")
    label = pd.array(rng.integers(0, 2, n), dtype="Int8")
    label[0] = pd.NA  # a mixed outcome
    return pd.DataFrame(
        {
            "wsa_judgment_id": [f"w{i}" for i in range(n)],
            "wsa_date": wsa_date.date,
            "wsa_submission_date": (wsa_date - pd.Timedelta(days=200)).date,
            "wsa_court": ["Wojewódzki Sąd Administracyjny w Warszawie"] * (n // 2)
            + ["Wojewódzki Sąd Administracyjny we Wrocławiu"] * (n - n // 2),
            "wsa_case_type": [["6115 Podatki od nieruchomości"], None] * (n // 2),
            "wsa_keywords": [["Podatki", "Nieruchomości"], ["Podatki"], None, []] * (n // 4),
            "wsa_decision": ["Oddalono skargę", "*Oddalono skargę", "Uchylono decyzję", None]
            * (n // 4),
            "wsa_reasons_chars": rng.integers(2_000, 80_000, n),
            "wsa_reasons": ["uzasadnienie"] * n,
            "nsa_judgment_id": [f"n{i}" for i in range(n)],
            "nsa_date": (wsa_date + pd.Timedelta(days=600)).date,
            "nsa_chamber": ["general", "financial"] * (n // 2),
            "label": label,
            "split": ["train", "validation", "test", "recent"] * (n // 4),
        }
    )


@pytest.fixture
def processed(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATASET_VERSION", "abc123abc123")
    path = tmp_path / "nsa-cassation-abc123abc123.parquet"
    dataset_frame().to_parquet(path, index=False)
    path.with_suffix(".json").write_text(json.dumps({"sha256": "abc123abc123ff", "rows": 40}))
    return tmp_path


def test_find_dataset_prefers_the_pinned_version(processed, tmp_path_factory):
    assert eda.find_dataset(processed).name == "nsa-cassation-abc123abc123.parquet"
    (processed / "nsa-cassation-ffffffffffff.parquet").write_bytes(b"")
    assert eda.find_dataset(processed).name == "nsa-cassation-abc123abc123.parquet"
    with pytest.raises(FileNotFoundError, match="see README"):
        eda.find_dataset(tmp_path_factory.mktemp("empty"))


def test_find_dataset_warns_about_another_version(processed, monkeypatch):
    monkeypatch.setattr(config, "DATASET_VERSION", "000000000000")
    with pytest.warns(UserWarning, match="not the version pinned"):
        assert eda.find_dataset(processed).name == "nsa-cassation-abc123abc123.parquet"
    (processed / "nsa-cassation-ffffffffffff.parquet").write_bytes(b"")
    with pytest.raises(RuntimeError, match="several dataset versions"):
        eda.find_dataset(processed)


def test_verify_dataset(processed, monkeypatch):
    path = eda.find_dataset(processed)
    with pytest.raises(RuntimeError, match="damaged"):  # sidecar hash is made up
        eda.verify_dataset(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".json").write_text(json.dumps({"sha256": digest}))
    with pytest.raises(RuntimeError, match="not the pinned version"):
        eda.verify_dataset(path)
    monkeypatch.setattr(config, "DATASET_VERSION", digest[:12])
    assert eda.verify_dataset(path) == digest


def test_load_dataset_skips_text_by_default(processed):
    path = eda.find_dataset(processed)
    df = eda.load_dataset(path)
    assert "wsa_reasons" not in df and "wsa_reasons_chars" in df
    assert df.attrs["sha256"] == "abc123abc123ff"
    assert df["wsa_date"].dtype.kind == "M"
    assert list(df["split"].cat.categories) == eda.SPLITS
    assert "wsa_reasons" in eda.load_dataset(path, text=True)
    assert list(eda.load_dataset(path, columns=["label", "wsa_reasons"]).columns) == [
        "label",
        "wsa_reasons",
    ]


@pytest.mark.parametrize(
    ("case_type", "expected"),
    [
        (["6115 Podatki od nieruchomości"], "6115"),
        (["611 Podatki", "6560"], "611"),
        (np.array(["6010 Pozwolenie na budowę"], dtype=object), "6010"),
        (["Inne"], None),
        ([], None),
        (None, None),
    ],
)
def test_case_code(case_type, expected):
    assert eda.case_code(case_type) == expected


@pytest.mark.parametrize(
    ("decision", "expected"),
    [
        ("Oddalono skargę", True),
        ("oddalono skargę", True),
        ("*Oddalono skargę w całości", True),
        ("Oddalono skargi", True),
        ("Uchylono zaskarżoną decyzję", False),
        ("Uchylono decyzję I i II instancji | Oddalono skargę w pozostałym zakresie", False),
        ("Oddalono skargę w części | Uchylono zaskarżoną decyzję w części", False),
        ("Oddalono skargę w części | Stwierdzono nieważność uchwały w części", False),
        ("*Oddalono skargę w części | *Stwierdzono przewlekłe prowadzenie postępowania", False),
        ("Oddalono skargę | Zobowiązano do wydania aktu", False),
        ("oddalono skargę na decyzję 2874 uchylono 2873 i poprzedzającą", False),
        ("Oddalono skargę | Odrzucono skargę", True),
        ("Oddalono skargę | Przyznano pełnomocnikowi z urzędu wynagrodzenie", True),
        ("oddalono skargę | oddalono wniosek o wstrzymanie wykonania zaskarżonej decyzji", True),
        ("Oddalono skargę na postanowienie stwierdzające uchybienie terminu", True),
        ("", None),
        (None, None),
    ],
)
def test_complaint_dismissed(decision, expected):
    assert eda.complaint_dismissed(decision) is expected


def test_add_features_and_labelled(processed):
    df = eda.add_features(eda.load_dataset(eda.find_dataset(processed)))
    assert df["wsa_court_short"].unique().tolist() == ["WSA w Warszawie", "WSA we Wrocławiu"]
    assert df.loc[0, "wsa_case_code"] == "6115" and df.loc[0, "wsa_case_group"] == "61"
    assert df.loc[0, "wsa_case_symbol"] == "611"
    assert (df["wsa_days_in_court"] == 200).all()
    assert (df["appeal_days"] == 600).all()
    assert df["wsa_complaint_dismissed"].isna().sum() == 10
    lab = eda.labelled(df)
    assert len(lab) == 39 and lab["label"].dtype == "int8"
    assert lab.attrs["sha256"] == "abc123abc123ff"


def test_wilson_interval():
    low, high = eda.wilson_interval(20, 100)
    assert low == pytest.approx(0.1334, abs=1e-4)
    assert high == pytest.approx(0.2888, abs=1e-4)
    low, high = eda.wilson_interval(0, 10)  # stays inside [0, 1] at the edge
    assert low == pytest.approx(0.0, abs=1e-12) and 0.25 < high < 0.31


def test_granted_by():
    df = pd.DataFrame({"g": list("aaaabbc"), "label": [1, 0, 0, 0, 1, 1, 0]})
    table = eda.granted_by(df, "g")
    assert table["n"].to_dict() == {"a": 4, "b": 2, "c": 1}
    assert table["granted"].to_dict() == {"a": 1, "b": 2, "c": 0}
    assert table.loc["a", "share"] == 0.25
    assert (table["ci_low"] <= table["share"]).all() and (table["share"] <= table["ci_high"]).all()
    assert eda.granted_by(df, "g", min_n=2).index.tolist() == ["a", "b"]
    assert eda.granted_by(df, "g", top=1).index.tolist() == ["a"]


def test_top_items_counts_each_row_once():
    df = pd.DataFrame(
        {"k": [["x", "y", "x"], ["x"], None, np.array(["y"], dtype=object)], "label": [1, 0, 1, 1]}
    )
    table = eda.top_items(df, "k")
    assert table.loc["x", ["n", "granted"]].tolist() == [2, 1]
    assert table.loc["y", ["n", "granted"]].tolist() == [2, 2]


def test_fill_rates():
    df = pd.DataFrame({"a": ["x", "", None, "y"], "b": [[1], [], None, [2]], "c": [1, 2, 3, None]})
    assert eda.fill_rates(df).to_dict() == {"a": 0.5, "b": 0.5, "c": 0.75}


def test_baseline_rule():
    rows = [("611", True, 0)] * 3 + [("611", True, 1)] + [("611", False, 1)] * 2
    rows += [("630", True, 0)] + [(None, True, 1)]
    df = pd.DataFrame(rows, columns=["wsa_case_symbol", "wsa_complaint_dismissed", "label"])
    rule = eda.baseline_rule(df, min_n=2)
    assert rule.loc[("611", True), "share"] == 0.25
    assert not rule.loc[("611", True), "fallback"]
    assert rule.loc[("611", True), "prediction"] == 0.25
    # One row only: falls back to the share of "complaint dismissed" over all symbols,
    # 1 granted of 5 (the row without a symbol is not used).
    assert rule.loc[("630", True), "fallback"]
    assert rule.loc[("630", True), "prediction"] == 0.2
    assert len(rule) == 3


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        (
            "po rozpoznaniu skargi kasacyjnej Jana K. od wyroku Wojewódzkiego Sądu "
            "Administracyjnego w Krakowie z dnia 5 maja 2015 r. sygn. akt II SA/Kr 1/15",
            "WSA judgment",
        ),
        (
            "skargi kasacyjnej Spółki A na postanowienie Wojewódzkiego Sądu\n"
            "Administracyjnego w Warszawie z dnia 3 czerwca 2005 r.",
            "WSA order",
        ),
        (
            "skargi kasacyjnej Józefa J. od wyroku Naczelnego Sądu Administracyjnego "
            "Ośrodek Zamiejscowy w Bydgoszczy z dnia 5 czerwca 2003 r.",
            "pre-2004 NSA judgment",
        ),
        (
            "skargi kasacyjnej R. K. na post. Wojewódzkiego Sądu Administracyjnego",
            "WSA, other wording",
        ),
        ("zażalenia Wojewody na postanowienie Naczelnego Sądu Administracyjnego", "other"),
        ("", "no operative part"),
        (None, "no operative part"),
    ],
)
def test_reviewed_ruling(sentence, expected):
    assert eda.reviewed_ruling(sentence) == expected


_WSA_BODY = "W Y R O K W IMIENIU RZECZYPOSPOLITEJ POLSKIEJ Dnia 3 sierpnia 2005 r. oddala skargę"


@pytest.mark.parametrize(
    ("sentence", "note"),
    [
        # note at the start, with and without the NSA docket
        (
            "W dniu 16 grudnia 2005r NSA uchylił wyrok do ponownego rozpoznania " + _WSA_BODY,
            "W dniu 16 grudnia 2005r NSA uchylił wyrok do ponownego rozpoznania ",
        ),
        (
            "W dniu 24 maja 2007r NSA Izba Gospodarcza w sprawie II GSK 4/07 uchyliła wyrok. "
            + _WSA_BODY,
            "W dniu 24 maja 2007r NSA Izba Gospodarcza w sprawie II GSK 4/07 uchyliła wyrok. ",
        ),
        # note in capitals: its own "WYROK" is not the heading
        (
            "W DNIU 5.01.2006 NSA UCHYLIŁ WYROK DO PONOWNEGO ROZPOZNANIA " + _WSA_BODY,
            "W DNIU 5.01.2006 NSA UCHYLIŁ WYROK DO PONOWNEGO ROZPOZNANIA ",
        ),
        # only the NSA docket, a typo in the verb, a participle
        (
            "W dniu 31 marca 2006r. w sprawie II FSK 462/05 uchylił wyrok do ponownego "
            "rozpoznania. " + _WSA_BODY,
            "W dniu 31 marca 2006r. w sprawie II FSK 462/05 uchylił wyrok do ponownego "
            "rozpoznania. ",
        ),
        (
            "W dniu 28.08.2007 NSA w sprawie IFSK 1119/06 uchyli wyrok. " + _WSA_BODY,
            "W dniu 28.08.2007 NSA w sprawie IFSK 1119/06 uchyli wyrok. ",
        ),
        (
            "Wyrok uchylony 1.09.2005r przez NSA " + _WSA_BODY,
            "Wyrok uchylony 1.09.2005r przez NSA ",
        ),
        # notes that the judgment became final
        (
            "ORZECZENIE STAŁO SIĘ PRAWOMOCNE W DNIU 18.09.2004 r. " + _WSA_BODY,
            "ORZECZENIE STAŁO SIĘ PRAWOMOCNE W DNIU 18.09.2004 r. ",
        ),
        (
            "WYROK JEST PRAWOMOCNY TYLKO W CZĘŚCI – W PKT II i III " + _WSA_BODY,
            "WYROK JEST PRAWOMOCNY TYLKO W CZĘŚCI – W PKT II i III ",
        ),
        # the WSA's own docket before the heading is not a note
        ("Sygn. akt I SA/Kr 1017/15 " + _WSA_BODY, ""),
        # finality in the WSA's own ruling, no heading before it
        ("nie podlega wykonaniu do czasu uprawomocnienia się wyroku", ""),
        # note at the end
        (
            "oddala skargę Na skutek skargi kasacyjnej skarżącej Naczelny Sąd Administracyjny "
            "w dniu 12.05.2005r uchylił zaskarżony wyrok.",
            " Na skutek skargi kasacyjnej skarżącej Naczelny Sąd Administracyjny "
            "w dniu 12.05.2005r uchylił zaskarżony wyrok.",
        ),
        # a judge with the title "Sędzia NSA" in the panel is not a note
        (
            "Wojewódzki Sąd Administracyjny w Łodzi w składzie: Przewodniczący Sędzia NSA "
            "Zygmunt Zgierski " + _WSA_BODY,
            "",
        ),
        # NSA named in the WSA's own ruling, no heading before it
        ("w przedmiocie spoczynku sędziego Naczelnego Sądu Administracyjnego uchyla akt", ""),
        (_WSA_BODY, ""),
        ("", ""),
        (None, ""),
    ],
)
def test_nsa_note(sentence, note):
    assert eda.nsa_note(sentence) == note
    if note:
        assert eda.strip_nsa_note(sentence) == sentence.replace(note, "")
    else:
        assert eda.strip_nsa_note(sentence) == sentence


_LONG = (
    "Wojewódzki Sąd Administracyjny w Warszawie po rozpoznaniu sprawy ze skargi na decyzję "
    "Dyrektora Izby Celnej w przedmiocie określenia wartości celnej samochodu sprowadzonego "
    "z zagranicy oddala skargę, ponieważ organ prawidłowo ustalił wartość transakcyjną towaru "
    "na podstawie katalogu i nie naruszył przepisów postępowania podatkowego ani celnego. "
)


def test_minhash_signature():
    assert eda.minhash_signature("za krótki tekst") is None
    assert eda.minhash_signature(None) is None
    sig = eda.minhash_signature(_LONG * 3)
    assert sig.shape == (32,)
    # digits and punctuation are ignored, so a new date or amount gives the same signature
    assert (
        eda.minhash_signature((_LONG * 3).replace("Warszawie", "Warszawie 12.05.2005,")) == sig
    ).all()


def test_near_duplicate_groups():
    other = (
        "Skarżący wniósł o uchylenie uchwały rady gminy w sprawie miejscowego planu "
        "zagospodarowania przestrzennego, zarzucając naruszenie prawa własności i brak "
        "konsultacji społecznych, a sąd uznał skargę za zasadną i stwierdził nieważność. "
    ) * 3
    sigs = [
        eda.minhash_signature(_LONG * 3),
        eda.minhash_signature(_LONG * 3 + "Dodatkowe zdanie na końcu."),
        eda.minhash_signature(other),
        None,
    ]
    groups = eda.near_duplicate_groups(sigs)
    assert groups[0] == groups[1]
    assert len({groups[0], groups[2], groups[3]}) == 3


def test_load_source(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({"judgment_id": ["/doc/A", "/doc/B"], "sentence": ["a", "b"]}).to_parquet(
        data / "data_0.parquet"
    )
    out = eda.load_source(["/doc/B"], ["judgment_id", "sentence"], raw=tmp_path)
    assert out.to_dict("records") == [{"judgment_id": "/doc/B", "sentence": "b"}]


def test_court_city():
    assert eda.court_city("Wojewódzki Sąd Administracyjny we Wrocławiu") == "Wrocław"
    assert eda.court_city("Wojewódzki Sąd Administracyjny w Gorzowie Wlkp.") == "Gorzów Wlkp."
    assert eda.court_city("Naczelny Sąd Administracyjny") is None


def test_official_statistics_cover_every_court():
    official = pd.read_csv(eda.OFFICIAL_STATISTICS)
    assert (official.groupby("report_year")["wsa"].nunique() == 16).all()
    assert set(official["wsa"]) == set(eda._COURT_CITY.values())
    parts = official["granted"] + official["dismissed"] + official["other"]
    assert (parts == official["disposed"]).all()


def test_official_coverage():
    court = "Wojewódzki Sąd Administracyjny w Opolu"
    df = pd.DataFrame(
        {
            "nsa_date": pd.to_datetime(["2019-05-01"] * 4 + ["2018-05-01"]),
            "wsa_court": [court] * 5,
            "nsa_outcome": ["granted", "dismissed", "dismissed", "mixed", "granted"],
        }
    )
    official = pd.DataFrame(
        {"report_year": [2019], "wsa": ["Opole"], "granted": [2], "dismissed": [2]}
    )
    row = eda.official_coverage(df, official).loc[(2019, "Opole")]
    assert row["dataset_granted"] == 1 and row["dataset_dismissed"] == 2
    assert row["dataset_mixed"] == 1
    assert row["coverage"] == 0.75 and row["coverage_granted"] == 0.5
    assert row["official_share"] == 0.5


def test_fill_rates_by():
    df = pd.DataFrame({"year": [2004, 2004, 2005, 2005], "k": [[], ["x"], ["y"], ["z"]]})
    table = eda.fill_rates_by(df, ["k"], "year")
    assert table["k"].to_dict() == {2004: 0.5, 2005: 1.0}


def test_plots_and_saving(processed, tmp_path):
    df = eda.labelled(eda.add_features(eda.load_dataset(eda.find_dataset(processed))))
    table = eda.granted_by(df, "nsa_chamber")
    figures = [
        eda.plot_granted(table, "Granted share by chamber", baseline=df["label"].mean()),
        eda.plot_granted(eda.granted_by(df, ["nsa_chamber", "split"]), "Two keys"),
        eda.plot_by_year(df, "Rows and granted share by year"),
        eda.plot_distribution(df, "wsa_reasons_chars", "Length of the statement of reasons"),
    ]
    png = eda.save_figure(figures[0], "chamber", figures=tmp_path / "img")
    assert png.read_bytes()[:4] == b"\x89PNG"
    csv = eda.save_table(table, "chamber", df.attrs["sha256"], results=tmp_path / "results")
    saved = pd.read_csv(csv)
    assert saved.columns.tolist()[0] == "nsa_chamber"
    assert (saved["dataset_sha256"] == "abc123abc123ff").all()

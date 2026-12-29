import numpy as np
import pandas as pd
import pytest

from nsa_cassation.models import metadata


def model_frame(n: int = 120) -> pd.DataFrame:
    """Rows with the columns ``features`` reads, as ``load_model_frame`` gives them."""
    rng = np.random.default_rng(0)
    dismissed = rng.random(n) < 0.6
    return pd.DataFrame(
        {
            "wsa_complaint_dismissed": pd.array(dismissed, dtype="boolean"),
            "wsa_decision": np.where(dismissed, "*Oddalono  skargę", "Uchylono zaskarżoną decyzję"),
            "wsa_case_symbol": rng.choice(["611", "601"], n),
            "wsa_case_code": rng.choice(["6110", "6011"], n),
            "wsa_case_type": [["6110 Podatek", "6559 Inne"]] * n,
            "wsa_court_short": rng.choice(["WSA w Warszawie", "WSA w Opolu"], n),
            "wsa_repertory": "SA",
            "wsa_challenged_authority": rng.choice(["Wojewoda", "Minister Finansów"], n),
            "wsa_judges": [["A", "B", "C"]] * n,
            "wsa_judge_rapporteur": rng.choice(["A", "B."], n),
            "wsa_presiding_judge": "C",
            "wsa_has_dissent": False,
            "wsa_has_thesis": [True] + [False] * (n - 1),
            "wsa_keywords": [["Podatki"], None] * (n // 2),
            "wsa_legal_bases": [
                [{"law": "Ustawa z dnia 29 sierpnia 1997 r. Ordynacja podatkowa - t.j."}]
            ]
            * n,
            "wsa_days_in_court": rng.integers(30, 600, n),
            "wsa_reasons_chars": rng.integers(2_000, 60_000, n),
            "wsa_sentence_chars": rng.integers(200, 1_000, n),
            "wsa_year": rng.integers(2010, 2018, n),
            "label": (rng.random(n) < np.where(dismissed, 0.15, 0.4)).astype(int),
        }
    )


@pytest.mark.parametrize(
    "law",
    [
        "Ustawa z dnia 29 sierpnia 1997 r. - Ordynacja podatkowa - tekst jedn.",
        "Ustawa z dnia 29 sierpnia 1997 r. Ordynacja podatkowa - tekst jednolity.",
        "Ustawa z dnia 29 sierpnia 1997 r. Ordynacja podatkowa - t.j.",
        "Ustawa z dnia 29 sierpnia 1997 r. Ordynacja podatkowa  - t. jedn.",
        "Ustawa z dnia 29 sierpnia 1997 r. Ordynacja podatkowa - tj.",
        "Ustawa z dnia 29 sierpnia 1997 r. Ordynacja podatkowa",
    ],
)
def test_normalise_law_joins_consolidated_texts(law):
    assert metadata.normalise_law(law) == "ustawa z dnia 29 sierpnia 1997 r ordynacja podatkowa"


def test_normalise_law_keeps_other_dashes_in_the_name():
    law = "Ustawa z dnia 14 czerwca 1960 r. - Kodeks postępowania administracyjnego"
    assert metadata.normalise_law(law) == (
        "ustawa z dnia 14 czerwca 1960 r kodeks postępowania administracyjnego"
    )
    assert metadata.normalise_law(None) is None
    assert metadata.normalise_law(float("nan")) is None
    assert metadata.normalise_law("  ") is None


def test_features_read_only_wsa_columns():
    df = model_frame()
    assert all(c.startswith("wsa_") for c in df.columns.drop("label"))
    X = metadata.features(df.drop(columns="label"))
    cols = metadata.columns(include=metadata.OPTIONAL_GROUPS)
    expected = {c for kinds in cols.values() for c in kinds}
    assert set(X.columns) == expected


def test_features_encode_missing_values_and_lists():
    df = model_frame(4)
    df.loc[1, "wsa_case_symbol"] = None
    df.loc[2, "wsa_judges"] = None
    X = metadata.features(df)
    assert X.loc[1, "wsa_case_symbol"] == "missing"
    assert X.loc[0, "wsa_secondary_code"] == "6559"
    assert X.loc[2, "wsa_panel_size"] == "missing"
    assert X["wsa_keywords_missing"].tolist() == [0, 1, 0, 1]
    assert X.loc[0, "wsa_laws"] == ["ustawa z dnia 29 sierpnia 1997 r ordynacja podatkowa"]
    ruling = X.loc[0, "wsa_complaint_dismissed"]
    assert X.loc[0, "wsa_ruling_x_symbol"] == f"{ruling}|{X.loc[0, 'wsa_case_symbol']}"


@pytest.mark.parametrize(
    ("case_type", "expected"),
    [
        (["6110 Podatek od towarów i usług", "6560"], "6560"),
        (["6150 Miejscowy plan", "6391 Skargi na uchwały rady gminy"], "6391"),
        (["6110 Podatek od towarów i usług"], "none"),
        (["6110 Podatek", "6110 Podatek"], "none"),
        ([], "none"),
        (None, "none"),
    ],
)
def test_secondary_code(case_type, expected):
    assert metadata.secondary_code(case_type) == expected


def test_backoff_falls_back_to_the_coarse_value_for_rare_codes():
    train = pd.DataFrame(
        {
            "wsa_case_code": ["6110", "6110", "6119", "missing"],
            "wsa_case_symbol": ["611", "611", "611", "missing"],
        }
    )
    enc = metadata.BackOff(min_count=2).fit(train)
    new = pd.DataFrame(
        {
            "wsa_case_code": ["6110", "6119", "6011", "missing"],
            "wsa_case_symbol": ["611"] * 2 + ["601", "missing"],
        }
    )
    assert enc.transform(new)["wsa_case_code"].tolist() == [
        "6110",
        "611 other",
        "601 other",
        "missing",
    ]
    assert list(enc.get_feature_names_out()) == ["wsa_case_code"]


def test_multihot_keeps_frequent_items_and_ignores_new_ones():
    items = pd.Series([["a", "b"], ["a"], ["c"], []], name="kw")
    enc = metadata.MultiHot(min_count=2).fit(items)
    assert list(enc.get_feature_names_out()) == ["kw=a", "kw:rare"]
    out = enc.transform(pd.Series([["a", "z"], ["a"], ["c", "z"], []])).toarray()
    assert out.tolist() == [[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]


def test_multihot_works_when_no_item_is_frequent():
    enc = metadata.MultiHot(min_count=5).fit(pd.Series([["a"], ["b"]], name="kw"))
    assert enc.transform(pd.Series([["a"], []])).toarray().tolist() == [[1.0], [0.0]]


def test_columns_drop_excluded_groups():
    cols = metadata.columns(exclude=("keywords", "legal_bases"))
    flat = {c for kinds in cols.values() for c in kinds}
    assert "wsa_keywords" not in flat and "wsa_laws" not in flat
    assert "wsa_case_symbol" in flat
    with pytest.raises(ValueError):
        metadata.columns(exclude=("nonsense",))


def test_judges_are_used_only_when_asked_for():
    default = {c for kinds in metadata.columns().values() for c in kinds}
    assert not default & set(metadata.JUDGE_COLUMNS)
    judges = metadata.columns(include=("judges",))
    assert set(metadata.JUDGE_COLUMNS) <= {c for kinds in judges.values() for c in kinds}


def test_judges_get_their_own_threshold():
    df = model_frame()
    X, y = metadata.features(df), df["label"].to_numpy()

    def judge_columns(**kwargs):
        model = metadata.build_pipeline(min_count=5, include=("judges",), **kwargs).fit(X, y)
        names = model.named_steps["encode"].get_feature_names_out()
        return [n for n in names if "judge" in n or "wsa_panel" in n]

    # Rapporteurs A and B appear about 60 times each, the panel names 120 times.
    assert len(judge_columns(judge_min_count=100)) < len(judge_columns(judge_min_count=10))


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Anna Juszczyk - Wiśniewska", "anna juszczyk-wiśniewska"),
        ("Anna Juszczyk-Wiśniewska", "anna juszczyk-wiśniewska"),
        ("Krystyna Józefczyk.", "krystyna józefczyk"),
        ("  Jan   Kowalski ", "jan kowalski"),
        (None, None),
        (float("nan"), None),
        (".", None),
    ],
)
def test_normalise_judge(name, expected):
    assert metadata.normalise_judge(name) == expected


def test_pipeline_fits_and_predicts_probabilities():
    df = model_frame()
    X, y = metadata.features(df), df["label"].to_numpy()
    model = metadata.build_pipeline(C=1.0, min_count=5).fit(X, y)
    p = model.predict_proba(X)[:, 1]
    assert p.shape == (len(df),) and np.all((p > 0) & (p < 1))
    coef = metadata.coefficients(model)
    assert {"feature", "coefficient", "odds_ratio"} <= set(coef.columns)
    assert coef["coefficient"].abs().is_monotonic_decreasing


def test_grid_scores_every_variant_and_C():
    df = model_frame()
    X, y = metadata.features(df), df["label"].to_numpy()
    table = metadata.grid(X[:80], y[:80], X[80:], y[80:], Cs=[0.1, 1.0])
    assert len(table) == 2 * len(metadata.VARIANTS)
    full = table[table["variant"] == "full"]["inputs"].iloc[0]
    reduced = table[table["variant"] == "no_keywords_legal_bases"]["inputs"].iloc[0]
    assert reduced < full


def test_choose_C_prefers_the_strongest_penalty_among_near_ties():
    table = pd.DataFrame(
        {
            "variant": ["a", "a", "a", "b", "b"],
            "C": [0.01, 0.1, 1.0, 0.1, 1.0],
            "auc": [0.600, 0.6195, 0.6200, 0.61, 0.63],
        }
    )
    chosen = metadata.choose_C(table)
    assert chosen.loc["a", "C"] == 0.1
    assert chosen.loc["b", "C"] == 1.0


def test_group_importance_has_one_row_per_group():
    df = model_frame()
    X, y = metadata.features(df), df["label"].to_numpy()
    table = metadata.group_importance(X[:80], y[:80], X[80:], y[80:], C=1.0)
    assert set(table.index) == set(metadata.GROUPS) - set(metadata.OPTIONAL_GROUPS)
    assert np.allclose(table.attrs["auc_full"] - table["auc_without"], table["auc_lost"])


def test_cited_articles_reads_article_numbers_of_one_statute():
    bases = [
        {
            "law": "Ustawa ... Prawo o postępowaniu przed sądami administracyjnymi",
            "article": "art. 185 § 1",
        },
        {
            "law": "Ustawa ... Prawo o postępowaniu przed sądami administracyjnymi",
            "article": "art.151",
        },
        {"law": "Ustawa ... Ordynacja podatkowa", "article": "art. 188"},
        {"law": None, "article": "art. 1"},
    ]
    assert metadata.cited_articles(bases, "postępowaniu przed sądami") == {151, 185}
    assert metadata.cited_articles(None, "postępowaniu przed sądami") == set()


def test_discretised_turns_lists_numbers_and_rare_values_into_categories():
    X = pd.DataFrame(
        {
            "kw": [["a", "b"], ["b", "a"], [], ["c"]],
            "num": [1.0, 2.0, 3.0, 4.0],
            "cat": ["x", "x", "y", "x"],
        }
    )
    D = metadata.discretised(X, min_count=2, bins=2)
    assert D["kw"].tolist() == ["a + b", "a + b", "rare", "rare"]
    assert D["num"].nunique() == 2
    assert D["cat"].tolist() == ["x", "x", "rare", "x"]


def test_associations_detect_nesting_and_independence():
    n = 400
    code = np.repeat(["6110", "6111", "6011", "6012"], n // 4)
    D = pd.DataFrame(
        {
            "code": code,
            "symbol": [c[:3] for c in code],
            "noise": np.tile(["a", "b"], n // 2),
        }
    )
    table = metadata.associations(D).set_index(["a", "b"])
    nested = table.loc[("code", "symbol")]
    assert nested["u_b_given_a"] == pytest.approx(1.0)
    assert nested["u_a_given_b"] == pytest.approx(0.5)
    assert table.loc[("code", "noise"), "cramers_v"] == pytest.approx(0.0, abs=0.01)
    assert table.loc[("symbol", "noise"), "u_a_given_b"] == pytest.approx(0.0, abs=1e-9)


def test_recency_check_trains_up_to_one_or_two_years_before():
    df = model_frame(400)
    X = metadata.features(df)
    table = metadata.recency_check(df, X, C=1.0, years=(2016, 2017), start=2010)
    assert len(table) == 4
    row = table.set_index(["year", "training"]).loc[(2017, "year_before")]
    assert row["trained_to"] == 2015
    assert row["train_rows"] == int(((df["wsa_year"] >= 2010) & (df["wsa_year"] <= 2015)).sum())
    with pytest.raises(AssertionError):
        metadata.recency_check(df, X, C=1.0, years=(2019,))

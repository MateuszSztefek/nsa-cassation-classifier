import pandas as pd
import pytest

from nsa_cassation.data.validation import (
    coder_agreement,
    confusion,
    draw_sample,
    make_sheet,
    read_sheet,
    score,
)

SIZES = {"dismissed": 5, "granted": 4, "mixed": 2, "rare_text": 3}


@pytest.fixture
def dataset():
    rows = []
    for i in range(60):
        outcome = ("dismissed", "granted", "mixed")[i % 3]
        # every tenth row has a decision text of its own
        decision = f"nietypowy tekst {i}" if i % 10 == 0 else f"typowy {outcome}"
        rows.append(
            {
                "wsa_judgment_id": f"/doc/W{i:03d}",
                "wsa_docket_number": f"II SA/Wa {i}/17",
                "wsa_date": pd.Timestamp("2017-05-01"),
                "wsa_court": "Wojewódzki Sąd Administracyjny w Warszawie",
                "nsa_judgment_id": f"/doc/N{i:03d}",
                "nsa_docket_number": f"I OSK {i}/18",
                "nsa_date": pd.Timestamp("2019-05-01"),
                "nsa_decision": decision,
                "nsa_outcome": outcome,
            }
        )
    return pd.DataFrame(rows)


def test_draw_sample_strata(dataset):
    sample = draw_sample(dataset, SIZES, rare_text_max=1, seed=1)
    assert sample["stratum"].value_counts().to_dict() == SIZES
    assert sample["wsa_judgment_id"].is_unique
    assert sample["sample_id"].tolist() == [f"S{i:03d}" for i in range(1, 15)]
    for stratum in ("dismissed", "granted", "mixed"):
        assert (sample.loc[sample["stratum"] == stratum, "nsa_outcome"] == stratum).all()
    rare = sample[sample["stratum"] == "rare_text"]
    assert rare["nsa_decision"].str.startswith("nietypowy").all()


def test_draw_sample_ignores_row_order_and_follows_seed(dataset):
    first = draw_sample(dataset, SIZES, rare_text_max=1, seed=1)
    shuffled = draw_sample(dataset.sample(frac=1, random_state=9), SIZES, rare_text_max=1, seed=1)
    other_seed = draw_sample(dataset, SIZES, rare_text_max=1, seed=2)
    assert first["wsa_judgment_id"].tolist() == shuffled["wsa_judgment_id"].tolist()
    assert first["wsa_judgment_id"].tolist() != other_seed["wsa_judgment_id"].tolist()


def test_draw_sample_takes_what_there_is(dataset):
    sample = draw_sample(dataset, {"mixed": 500, "rare_text": 500}, rare_text_max=1, seed=1)
    assert (sample["stratum"] == "mixed").sum() == 20
    assert (sample["stratum"] == "rare_text").sum() == 4  # 6 rare rows, 2 already taken as mixed


def test_make_sheet_is_blind(dataset):
    sample = draw_sample(dataset, SIZES, rare_text_max=1, seed=1)
    sentences = pd.Series({i: f"sentencja {i}" for i in dataset["nsa_judgment_id"]})
    sheet = make_sheet(sample, sentences)
    assert not {"nsa_outcome", "nsa_decision", "stratum"} & set(sheet.columns)
    row = sheet.iloc[0]
    judgment_id = sample.iloc[0]["nsa_judgment_id"]
    assert row["nsa_url"] == f"https://orzeczenia.nsa.gov.pl{judgment_id}"
    assert row["nsa_sentence"] == f"sentencja {judgment_id}"
    assert (sheet[["human_outcome", "human_pair_ok", "coder", "comment"]] == "").all().all()


def filled_sheet(key, wrong=(), blank=()):
    sheet = key[["sample_id"]].copy()
    sheet["human_outcome"] = key["nsa_outcome"]
    sheet.loc[sheet["sample_id"].isin(wrong), "human_outcome"] = "other"
    sheet.loc[sheet["sample_id"].isin(blank), "human_outcome"] = ""
    sheet["human_pair_ok"] = "yes"
    return sheet


def test_score_and_confusion(dataset, tmp_path):
    key = draw_sample(dataset, SIZES, rare_text_max=1, seed=1)
    path = tmp_path / "sheet.csv"
    sheet = filled_sheet(key, wrong=["S001", "S002"], blank=["S003"])
    sheet.loc[3, "human_outcome"] = sheet.loc[3, "human_outcome"].upper() + " "  # typed by hand
    sheet.loc[4, "human_pair_ok"] = "nie"
    sheet.loc[5, "human_pair_ok"] = ""
    sheet.to_csv(path, index=False, sep=";", encoding="utf-8-sig")  # as saved by Excel

    table = score(read_sheet(path), key).set_index("stratum")
    assert table.loc["all", "sampled"] == 14
    assert table.loc["all", "coded"] == 13
    assert table.loc["all", "agree"] == 11
    assert table.loc["all", "agree_share"] == round(11 / 13, 4)
    assert table.loc["all", "pair_answered"] == 13 and table.loc["all", "pair_ok"] == 12
    assert table.drop("all")["sampled"].to_dict() == SIZES

    matrix = confusion(read_sheet(path), key)
    assert matrix.to_numpy().sum() == 13
    assert matrix["other"].sum() == 2


def test_read_sheet_rejects_unknown_outcomes(tmp_path):
    path = tmp_path / "sheet.csv"
    pd.DataFrame({"sample_id": ["S001"], "human_outcome": ["uwzględniona"]}).to_csv(
        path, index=False
    )
    with pytest.raises(RuntimeError, match="human_outcome must be one of"):
        read_sheet(path)
    pd.DataFrame({"sample_id": ["S001"]}).to_csv(path, index=False)
    with pytest.raises(RuntimeError, match="no column"):
        read_sheet(path)


def test_coder_agreement():
    first = pd.DataFrame(
        {"sample_id": list("abcdef"), "human_outcome": ["granted"] * 3 + ["dismissed"] * 2 + [""]}
    )
    second = pd.DataFrame(
        {
            "sample_id": list("abcdef"),
            "human_outcome": ["granted", "granted", "dismissed", "dismissed", "dismissed", "mixed"],
        }
    )
    result = coder_agreement(first, second)
    # 5 rows coded by both, 4 equal; chance agreement 0.6*0.4 + 0.4*0.6 = 0.48
    assert result == {"rows": 5, "agreement": 0.8, "kappa": round((0.8 - 0.48) / 0.52, 4)}
    assert coder_agreement(first, first.assign(human_outcome=""))["rows"] == 0

import pandas as pd
import pytest

from nsa_cassation.data.pairs import check, flow_table, pair, select_cassation_judgments

NSA = "Naczelny Sąd Administracyjny"
WSA = "Wojewódzki Sąd Administracyjny w Warszawie"
DISMISSED = ["Oddalono skargę kasacyjną"]
GRANTED = ["Uchylono zaskarżony wyrok i oddalono skargę"]


def judgment(jid, docket, jtype, date, court, decision=None):
    return {
        "judgment_id": jid,
        "docket_number": docket,
        "judgment_type": jtype,
        "judgment_date": pd.Timestamp(date),
        "court_name": court,
        "decision": decision,
    }


def wsa(jid, docket, date):
    return judgment(jid, docket, "Wyrok WSA w Warszawie", date, WSA, ["Oddalono skargę"])


def nsa(jid, docket, date, decision):
    return judgment(jid, docket, "Wyrok NSA", date, NSA, decision)


def link(source, linked, linked_type="Wyrok WSA w Warszawie"):
    return {"source_id": source, "linked_id": linked, "linked_type": linked_type}


@pytest.fixture
def source():
    judgments = pd.DataFrame(
        [
            wsa("w1", "II SA/Wa 1/20", "2020-03-01"),
            wsa("w2", "II SA/Wa 2/20", "2020-03-02"),
            wsa("w3", "II SAB/Wa 3/20", "2020-03-03"),
            wsa("w4", "II SA/Wa 4/20", "2020-03-04"),
            wsa("w5", "II SA/Wa 5/20", "2020-03-05"),
            wsa("w6", "II SA/Wa 6/23", "2023-01-01"),
            nsa("n1", "I OSK 1/21", "2021-06-01", DISMISSED),  # plain pair
            nsa("n2", "II FSK 2/21", "2021-06-02", GRANTED),  # two WSA links
            nsa("n3", "I OSK 3/21", "2021-06-03", GRANTED),  # SAB case
            nsa("n4", "II GSK 4/21", "2021-06-04", DISMISSED),  # no link
            nsa("n5", "I OSK 5/21", "2021-06-05", DISMISSED),  # link outside the source
            nsa("n6", "I OSK 6/21", "2021-06-06", DISMISSED),  # WSA judgment is later
            nsa("n7", "I OSK 7/21", "2021-06-07", DISMISSED),  # same WSA as n8, conflict
            nsa("n8", "I OSK 8/21", "2021-06-08", GRANTED),
            nsa("n9", "I OSK 9/21", "2021-06-09", DISMISSED),  # same WSA as n10, agree
            nsa("n10", "I OSK 10/21", "2021-06-10", DISMISSED),
            # not cassation judgments
            judgment("o1", "I OZ 1/21", "Postanowienie NSA", "2021-06-01", NSA, None),
            judgment("o2", "I OSK 11/21", "Postanowienie NSA", "2021-06-01", NSA, None),
            nsa("o3", "I OPS 1/21", "2021-06-01", DISMISSED),
        ]
    )
    links = pd.DataFrame(
        [
            link("n1", "w1"),
            link("n1", "x1", "Postanowienie NSA"),  # other rulings are ignored
            link("n2", "w1"),
            link("n2", "w2"),
            link("n3", "w3"),
            link("n5", "missing"),
            link("n6", "w6"),
            link("n7", "w4"),
            link("n8", "w4"),
            link("n9", "w5"),
            link("n10", "w5"),
            link("w1", "n1", "Wyrok NSA"),  # links listed by WSA judgments are not used
        ]
    )
    return judgments, links


def test_select_cassation_judgments(source):
    judgments, _ = source
    cassation = select_cassation_judgments(judgments)
    assert sorted(cassation["nsa_judgment_id"]) == sorted(f"n{i}" for i in range(1, 11))
    row = cassation.set_index("nsa_judgment_id").loc["n2"]
    assert row["nsa_chamber"] == "financial"
    assert row["nsa_outcome"] == "granted"
    assert row["label"] == 1


def test_pair_statuses(source):
    judgments, links = source
    pairs = pair(select_cassation_judgments(judgments), links, judgments)
    check(pairs)
    assert pairs.set_index("nsa_judgment_id")["status"].astype(str).to_dict() == {
        "n1": "paired",
        "n2": "several_wsa_links",
        "n3": "paired",
        "n4": "no_wsa_link",
        "n5": "wsa_not_in_source",
        "n6": "wsa_not_earlier",
        "n7": "same_wsa_conflict",
        "n8": "same_wsa_conflict",
        "n9": "paired",  # the earlier of two agreeing judgments is kept
        "n10": "same_wsa_duplicate",
    }


def test_pair_columns(source):
    judgments, links = source
    pairs = pair(select_cassation_judgments(judgments), links, judgments)
    row = pairs.set_index("nsa_judgment_id").loc["n3"]
    assert row["wsa_judgment_id"] == "w3"
    assert row["wsa_docket_number"] == "II SAB/Wa 3/20"
    assert row["wsa_repertory"] == "SAB"
    assert row["wsa_court"] == WSA
    assert row["wsa_date"] == pd.Timestamp("2020-03-03")
    assert row["n_wsa_links"] == 1
    assert pairs.set_index("nsa_judgment_id").loc["n1", "n_wsa_links"] == 1


def test_flow_table_adds_up(source):
    judgments, links = source
    pairs = pair(select_cassation_judgments(judgments), links, judgments)
    flow = flow_table(judgments, pairs, "abc").set_index(["group", "step"])["records"]
    assert flow["source", "records in the source"] == len(judgments)
    assert flow["source", "NSA cassation judgments (OSK, FSK, GSK)"] == 10
    assert flow["status"].sum() == 10
    assert flow["paired by outcome"].sum() == flow["status", "paired"] == 3
    assert flow["paired", "with a binary label"] == 3

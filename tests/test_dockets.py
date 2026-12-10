import pytest

from nsa_cassation.data.dockets import Docket, parse_docket, repertory


@pytest.mark.parametrize(
    ("docket", "expected"),
    [
        ("II SA/Wa 1234/20", Docket("II", "SA", "Wa", 1234, 2020)),
        ("I OSK 567/21", Docket("I", "OSK", None, 567, 2021)),
        ("III FSK 3038/21", Docket("III", "FSK", None, 3038, 2021)),
        ("II GSK 12/05", Docket("II", "GSK", None, 12, 2005)),
        ("III SA/Łd 980/11", Docket("III", "SA", "Łd", 980, 2011)),
        ("II SAB/Kr 45/19", Docket("II", "SAB", "Kr", 45, 2019)),
        # 2004-2005 NSA dockets have no division
        ("FSK 230/04", Docket(None, "FSK", None, 230, 2004)),
        # pre-2004 formats
        ("SA/Sz 829/02", Docket(None, "SA", "Sz", 829, 2002)),
        ("II SA 2120-2121/95", Docket("II", "SA", None, 2120, 1995)),
        ("6/II SA 3848/03", Docket("II", "SA", None, 3848, 2003)),
        ("I SA 512-513/86", Docket("I", "SA", None, 512, 1986)),
        # stray whitespace
        ("  II  SA/Wa   7/09 ", Docket("II", "SA", "Wa", 7, 2009)),
    ],
)
def test_parse_docket(docket, expected):
    assert parse_docket(docket) == expected


@pytest.mark.parametrize(
    "docket", [None, float("nan"), "", "II SA/Wa 1234", "sygn. akt II SA/Wa 1/20", "abc"]
)
def test_parse_docket_rejects_other_shapes(docket):
    assert parse_docket(docket) is None


def test_repertory():
    assert repertory("I OSK 567/21") == "OSK"
    assert repertory("II OZ 100/20") == "OZ"
    assert repertory("nonsense") is None

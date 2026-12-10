import pytest

from nsa_cassation.data.labels import binary_label, classify_decision, decision_text

# Every text below is a value found in the source (lower- or mixed-case as published).
CASES = [
    # dismissed
    ("Oddalono skargę kasacyjną", "dismissed"),
    ("Oddalono skargi kasacyjne", "dismissed"),
    ("Oddalono skargę kasacyjną | Zasądzono zwrot kosztów postępowania", "dismissed"),
    ("oddalono skargę kasacyjną i umorzono postępowanie", "dismissed"),
    # granted
    (
        "Uchylono zaskarżony wyrok i przekazano sprawę do ponownego rozpoznania "
        "przez Wojewódzki Sąd Administracyjny",
        "granted",
    ),
    ("Uchylono zaskarżony wyrok i oddalono skargę", "granted"),
    ("Uchylono zaskarżony wyrok oraz decyzję I i II instancji", "granted"),
    ("uchylono zaskarżony wyrok i interpretację indywidualną", "granted"),
    ("Uchylono zaskarżone wyroki i przekazano sprawę do ponownego rozpoznania", "granted"),
    ("Uchyla zaskarżony wyrok oraz uchwałę organu administracji", "granted"),
    ("uchylono zakarżony wyrok oraz zaskarżoną decyzję i umorzono postępowanie", "granted"),
    # the judgment is reversed in full, only the act under review in part
    ("Uchylono zaskarżony wyrok i stwierdzono nieważność uchwały w części", "granted"),
    ("Uchylono zaskarżony wyrok oraz decyzję organu II instancji w części", "granted"),
    # mixed: reversed in part
    (
        "Uchylono zaskarżony wyrok w części i przekazano sprawę do ponownego rozpoznania "
        "przez Wojewódzki Sąd Administracyjny",
        "mixed",
    ),
    ("uchylono zaskarżony wyrok w części", "mixed"),
    (
        "uchylono zaskrżony wyrok w części i oddalono skargę kasacyjną w pozostałym zakresie",
        "mixed",
    ),
    ("uchylono zask. wyr. w części i stw. że bezcz. nie miała miej. z raż. nar. prawa", "mixed"),
    # mixed: one appeal granted, another dismissed
    (
        "Uchylono zaskarżony wyrok i przekazano sprawę WSA do ponownego rozpoznania "
        "2.Oddalono skargę kasacyjną",
        "mixed",
    ),
    ("Oddala skargę kasacyjną, uchyla zaskarżony wyrok i oddala skargę", "mixed"),
    ("uchylono zaskarżony wyrok w części, w pozostałej części skargę kasacyjną oddalono", "mixed"),
    ("oddalono skargę kasacyjną w części", "mixed"),
    (
        "oddalono skargę kasacyjną w części, w pozostałym zakresie odrzucono skargę kasaacyjną",
        "mixed",
    ),
    # other
    ("Oddalono skargę o wznowienie postępowania", "other"),
    ("Odrzucono skargę kasacyjną", "other"),
    ("Umorzono postępowanie kasacyjne | Zasądzono zwrot wpisu sądowego", "other"),
    ("Oddalono skargę", "other"),
    ("uchylono wyrok nsa, uchylono wyrok wsa i umorzono postępowanie", "other"),
    ("uchylono zaskarżony wyrok nsa w całości i oddalono skargę kasacyjną", "other"),
    ("wznowiono postępowanie, uchylono orzeczenie nsa i oddalono skargę kasacyjną", "other"),
    ("uchylono zaskarżone postanowienie", "other"),
    ("Zasądzono zwrot kosztów postępowania", "other"),
    # missing
    ("", "missing"),
    (None, "missing"),
    ("   ", "missing"),
]


@pytest.mark.parametrize(("text", "expected"), CASES)
def test_classify_decision(text, expected):
    assert classify_decision(text) == expected


def test_decision_text_joins_and_normalises_whitespace():
    assert decision_text(["Oddalono  skargę\nkasacyjną", " Zasądzono zwrot kosztów "]) == (
        "Oddalono skargę kasacyjną | Zasądzono zwrot kosztów"
    )
    assert decision_text(None) == ""
    assert decision_text([]) == ""
    assert decision_text(["", None]) == ""


def test_binary_label():
    assert binary_label("granted") == 1
    assert binary_label("dismissed") == 0
    assert all(binary_label(o) is None for o in ("mixed", "other", "missing"))

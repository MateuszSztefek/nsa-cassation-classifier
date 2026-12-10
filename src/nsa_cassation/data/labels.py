"""Outcome of a cassation appeal, read from the ``decision`` field of an NSA judgment.

The field is a list of short standardised phrases describing the ruling, for
example ``["Oddalono skargę kasacyjną"]`` or ``["Uchylono zaskarżony wyrok i
przekazano sprawę do ponownego rozpoznania przez Wojewódzki Sąd Administracyjny",
"Zasądzono zwrot kosztów postępowania"]``. The phrases are typed by court staff,
so there are hundreds of variants and some typos.

Outcomes:

- ``dismissed``  the cassation appeal was dismissed, the WSA judgment stands
- ``granted``    the WSA judgment was reversed in full
- ``mixed``      reversed in part, or one appeal granted and another dismissed
- ``other``      no ruling on the merits of a cassation appeal (reopened
                 proceedings, discontinuance, rejection, rectification ...)
- ``missing``    the field is empty

Only ``dismissed`` and ``granted`` get a binary label.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

OUTCOMES = ("dismissed", "granted", "mixed", "other", "missing")
SEPARATOR = " | "

# "zaskarżony wyrok", with the typos and abbreviations found in the source.
_CHALLENGED_JUDGMENT = r"(?:zaskarżon\w+|zaskrżon\w+|zakarżon\w+|zask\.)\s+(?:wyrok\w*|wyr\.)"
_REVERSED = re.compile(rf"uchyl\w*\s+{_CHALLENGED_JUDGMENT}")
_REVERSED_IN_PART = re.compile(rf"uchyl\w*\s+{_CHALLENGED_JUDGMENT}\s+w\s+części")
_CASSATION = r"skarg\w+\s+kasa+cyjn\w+"
_DISMISSED = re.compile(rf"oddal\w*\s+{_CASSATION}|{_CASSATION}\s+oddal\w+")
_DISMISSED_IN_PART = re.compile(rf"oddal\w*\s+{_CASSATION}\s+w\s+części")
# Reopened proceedings review an earlier NSA judgment, not a WSA judgment.
_REOPENING = re.compile(r"wznowi|(?:wyrok\w*|orzeczeni\w+|postanowieni\w+)\s+nsa")


def decision_text(decision: Iterable[str] | None) -> str:
    """The ``decision`` list as one string, as stored in the pipeline's files."""
    if decision is None:
        return ""
    return SEPARATOR.join(" ".join(part.split()) for part in decision if part and part.strip())


def classify_decision(text: str | None) -> str:
    """Outcome of the cassation appeal for a ``decision`` text."""
    if not text or not text.strip():
        return "missing"
    text = " ".join(text.lower().split())
    if _REOPENING.search(text):
        return "other"
    reversed_ = bool(_REVERSED.search(text))
    dismissed = bool(_DISMISSED.search(text))
    if reversed_ and dismissed:
        return "mixed"
    if reversed_:
        return "mixed" if _REVERSED_IN_PART.search(text) else "granted"
    if dismissed:
        return "mixed" if _DISMISSED_IN_PART.search(text) else "dismissed"
    return "other"


def binary_label(outcome: str) -> int | None:
    """1 for ``granted``, 0 for ``dismissed``, ``None`` for every other outcome."""
    return {"granted": 1, "dismissed": 0}.get(outcome)

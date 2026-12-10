"""Parsing of administrative-court docket numbers (sygnatury akt).

A docket number such as ``II SA/Wa 1234/20`` or ``I OSK 567/21`` consists of an
optional division (Roman numeral), a repertory symbol, for voivodeship courts
the court code after a slash, the case number and a two-digit year. The
repertory says what kind of case it is, which is all the pipeline needs:

- ``SA``   complaint against an administrative act, heard by a voivodeship court
- ``SAB``  complaint against an authority's inaction or excessive delay
- ``OSK``, ``FSK``, ``GSK``  cassation appeal heard by the Supreme Administrative
  Court in its General Administrative, Financial or Commercial Chamber
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_DOCKET = re.compile(
    r"""
    (?:(?P<prefix>\d+)/)?                 # pre-2004 section prefix: "6/II SA 3848/03"
    (?:(?P<division>[IVX]+)\s+)?          # absent in 2004-2005 NSA dockets: "FSK 230/04"
    (?P<repertory>[A-Z]+)
    (?:/(?P<court>[^\W\d_]+))?            # voivodeship court code: Wa, Łd, Gl ...
    \s+
    (?P<number>\d+)(?:-\d+)?              # joined cases: "2120-2121/95"
    /(?P<year>\d{2})
    """,
    re.VERBOSE,
)

CASSATION_REPERTORIES = {"OSK": "general", "FSK": "financial", "GSK": "commercial"}
FIRST_INSTANCE_REPERTORIES = {"SA", "SAB"}


@dataclass(frozen=True)
class Docket:
    """Components of a docket number."""

    division: str | None
    repertory: str
    court: str | None
    number: int
    year: int


def parse_docket(docket: str | None) -> Docket | None:
    """Split a docket number into its components; ``None`` if it has another shape."""
    if not isinstance(docket, str):  # None, or NaN coming from pandas
        return None
    match = _DOCKET.fullmatch(" ".join(docket.split()))
    if match is None:
        return None
    year = int(match["year"])
    return Docket(
        division=match["division"],
        repertory=match["repertory"],
        court=match["court"],
        number=int(match["number"]),
        # The oldest judgments in the source are from 1981.
        year=1900 + year if year >= 81 else 2000 + year,
    )


def repertory(docket: str | None) -> str | None:
    """Repertory symbol of a docket number, ``None`` if it cannot be parsed."""
    parsed = parse_docket(docket)
    return parsed.repertory if parsed else None

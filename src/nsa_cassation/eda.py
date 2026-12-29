"""Shared code for the exploratory notebooks over the frozen dataset.

Notebooks stay thin: they load the dataset, call these functions and look at the
output. Anything a second notebook would copy lives here instead.

Typical start of a notebook::

    from nsa_cassation import eda

    df = eda.add_features(eda.load_dataset())   # metadata only, a few seconds
    lab = eda.labelled(df)                      # rows with a binary label
    eda.granted_by(lab, "nsa_chamber")

The text columns (statement of reasons and so on) are several gigabytes in
memory, so ``load_dataset`` leaves them out unless asked: pass ``text=True`` or
name the columns you need.
"""

from __future__ import annotations

import json
import re
import warnings
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.figure import Figure

from nsa_cassation import config

TEXT_COLUMNS = ["wsa_thesis", "wsa_sentence", "wsa_reasons", "wsa_dissenting_opinion"]
SPLITS = ["train", "validation", "test", "recent"]

# Two categorical colours, checked for colour-blind separation and contrast on white.
BLUE, ORANGE = "#2a78d6", "#eb6834"
GRID, AXIS, INK_MUTED = "#e1e0d9", "#c3c2b7", "#666666"

STYLE = {
    "figure.dpi": 110,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": AXIS,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.titlelocation": "left",
    "axes.titleweight": "bold",
    "axes.labelcolor": INK_MUTED,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "legend.frameon": False,
}
# Applied on import, for every figure of the session. A temporary rc_context is
# not an option: leaving it undoes the settings the notebook's inline backend
# makes on first use, and later figures are then not displayed.
plt.rcParams.update(STYLE)


# --- loading -----------------------------------------------------------------


def find_dataset(processed: Path | None = None) -> Path:
    """Path of the frozen dataset in ``processed``.

    Prefers the version pinned as ``config.DATASET_VERSION``. Another version is
    returned with a warning if it is the only one there, so that results are not
    compared across versions by accident.
    """
    processed = processed or config.PROCESSED_DIR
    pinned = processed / f"{config.DATASET_NAME}-{config.DATASET_VERSION}.parquet"
    if pinned.exists():
        return pinned
    found = sorted(processed.glob(f"{config.DATASET_NAME}-*.parquet"))
    if not found:
        raise FileNotFoundError(
            f"{pinned.name} not found in {processed}; copy it there together with its "
            ".json file (see README) or build it with nsa-dataset"
        )
    if len(found) > 1:
        names = ", ".join(p.name for p in found)
        raise RuntimeError(f"several dataset versions in {processed} ({names}); pass a path")
    warnings.warn(
        f"{found[0].name} is not the version pinned in config.py ({config.DATASET_VERSION}); "
        "results will not be comparable with the rest of the team",
        stacklevel=2,
    )
    return found[0]


def verify_dataset(path: Path | None = None) -> str:
    """Check the dataset file against its sidecar and the pinned version.

    Hashes the whole file (a few seconds) and returns its SHA-256; raises
    ``RuntimeError`` if the file is damaged or is another version.
    """
    from nsa_cassation.data.download import sha256_of

    path = path or find_dataset()
    digest = sha256_of(path)
    recorded = load_sidecar(path)["sha256"]
    if digest != recorded:
        raise RuntimeError(f"{path.name} is damaged: SHA-256 {digest}, sidecar says {recorded}")
    if not digest.startswith(config.DATASET_VERSION):
        raise RuntimeError(
            f"{path.name} is intact but is not the pinned version {config.DATASET_VERSION}"
        )
    return digest


def load_sidecar(path: Path | None = None) -> dict[str, Any]:
    """The JSON sidecar of the dataset: hash, record flow, splits, columns."""
    path = path or find_dataset()
    return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))


def load_dataset(
    path: Path | None = None, text: bool = False, columns: Iterable[str] | None = None
) -> pd.DataFrame:
    """Load the dataset, without the large text columns unless asked.

    The dataset's SHA-256 is kept in ``df.attrs["sha256"]`` for ``save_table``
    and ``save_figure``.
    """
    path = path or find_dataset()
    if columns is None:
        names = pq.read_schema(path).names
        columns = names if text else [c for c in names if c not in TEXT_COLUMNS]
    df = pd.read_parquet(path, columns=list(columns))
    for column in ("wsa_date", "wsa_submission_date", "nsa_date"):
        if column in df:
            df[column] = pd.to_datetime(df[column])
    if "split" in df:
        df["split"] = pd.Categorical(df["split"], categories=SPLITS, ordered=True)
    df.attrs["sha256"] = load_sidecar(path)["sha256"]
    return df


# --- derived columns ---------------------------------------------------------

_CASE_CODE = re.compile(r"\d{3,4}")
_COURT = re.compile(r"Wojewódzki Sąd Administracyjny")


def case_code(case_type: Iterable[str] | None) -> str | None:
    """Subject code of the first case-type entry, e.g. ``6115`` for property tax."""
    if case_type is None or len(case_type) == 0:
        return None
    match = _CASE_CODE.match(case_type[0].strip())
    return match.group() if match else None


# Verbs of a ruling that upholds a complaint at least in part: annulment, a
# finding of nullity, inaction or delay, an order to act, a complaint allowed.
_UPHELD = re.compile(r"(?<![a-ząćęłńóśźż])(uchylono|stwierdzono|zobowiązano|uwzględniono)\b")


def complaint_dismissed(wsa_decision: str | None) -> bool | None:
    """True if the WSA dismissed the complaint, False if it ruled otherwise.

    True needs the ruling to start with a dismissal and no part of it to uphold
    the complaint, so "Oddalono skargę w części | Uchylono decyzję w części" is
    False whatever the order of the parts. Side orders (costs, rejecting a
    co-complainant's complaint, refusing a stay) leave a dismissal True.
    """
    if not isinstance(wsa_decision, str) or not wsa_decision.strip():
        return None
    text = wsa_decision.lstrip("* ").lower()
    return text.startswith("oddalono skarg") and not _UPHELD.search(text)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add columns that most analyses need; every one comes from ``wsa_*`` inputs.

    ``wsa_year``, ``wsa_court_short``, ``wsa_case_code``, ``wsa_case_symbol``
    (first three digits, the basic subject symbol, e.g. ``611`` for taxes),
    ``wsa_case_group`` (first two digits), ``wsa_complaint_dismissed``,
    ``wsa_days_in_court`` (filing to judgment), and, from the outcome side and
    for description only, ``nsa_year`` and ``appeal_days`` (WSA to NSA judgment).
    """
    out = df.copy()
    out["wsa_year"] = out["wsa_date"].dt.year
    out["wsa_court_short"] = out["wsa_court"].str.replace(_COURT, "WSA", regex=True)
    out["wsa_case_code"] = out["wsa_case_type"].map(case_code)
    out["wsa_case_symbol"] = out["wsa_case_code"].str[:3]
    out["wsa_case_group"] = out["wsa_case_code"].str[:2]
    out["wsa_complaint_dismissed"] = out["wsa_decision"].map(complaint_dismissed).astype("boolean")
    out["wsa_days_in_court"] = (out["wsa_date"] - out["wsa_submission_date"]).dt.days
    out["nsa_year"] = out["nsa_date"].dt.year
    out["appeal_days"] = (out["nsa_date"] - out["wsa_date"]).dt.days
    out.attrs = dict(df.attrs)
    return out


def labelled(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with a binary label (drops mixed outcomes)."""
    out = df[df["label"].notna()].copy()
    out["label"] = out["label"].astype("int8")
    out.attrs = dict(df.attrs)
    return out


# --- tables ------------------------------------------------------------------


def wilson_interval(granted: Any, n: Any, z: float = 1.96) -> tuple[Any, Any]:
    """95% Wilson confidence interval for a share ``granted / n``."""
    granted, n = np.asarray(granted, dtype=float), np.asarray(n, dtype=float)
    share = granted / n
    centre = (share + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(share * (1 - share) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def _rates(groups: Any) -> pd.DataFrame:
    table = groups["label"].agg(n="size", granted="sum")
    table["share"] = table["granted"] / table["n"]
    table["ci_low"], table["ci_high"] = wilson_interval(table["granted"], table["n"])
    return table


def overview(df: pd.DataFrame) -> pd.Series:
    """Headline numbers of a (sub)set of the dataset."""
    lab = df["label"].dropna()
    return pd.Series(
        {
            "rows": len(df),
            "with a binary label": len(lab),
            "granted": int(lab.sum()),
            "granted share": round(float(lab.mean()), 4) if len(lab) else None,
            "WSA judgments from": df["wsa_date"].min().date(),
            "WSA judgments to": df["wsa_date"].max().date(),
            "NSA judgments to": df["nsa_date"].max().date(),
        }
    )


def granted_by(
    df: pd.DataFrame, by: str | list[str], min_n: int = 1, top: int | None = None
) -> pd.DataFrame:
    """Rows, granted appeals and granted share (with a 95% interval) per group.

    Expects labelled rows. Groups smaller than ``min_n`` are dropped; ``top``
    keeps the largest groups, otherwise the order of the group values is kept.
    """
    table = _rates(df.groupby(by, observed=True))
    table = table[table["n"] >= min_n]
    if top is not None:
        table = table.sort_values("n", ascending=False).head(top)
    return table


def granted_by_quantile(df: pd.DataFrame, column: str, bins: int = 5) -> pd.DataFrame:
    """Granted share across quantile bins of a numeric column."""
    return _rates(df.groupby(pd.qcut(df[column], bins, duplicates="drop"), observed=True))


def top_items(df: pd.DataFrame, column: str, top: int = 20) -> pd.DataFrame:
    """For a list column (keywords, judges): rows mentioning each item and their granted share."""
    rows: Counter[str] = Counter()
    granted: Counter[str] = Counter()
    for items, label in zip(df[column], df["label"], strict=True):
        for item in set(items) if items is not None else ():
            rows[item] += 1
            granted[item] += int(label)
    table = pd.DataFrame({"n": pd.Series(rows, dtype="int64")})
    table["granted"] = pd.Series(granted, dtype="int64")
    table = table.sort_values("n", ascending=False).head(top)
    table["share"] = table["granted"] / table["n"]
    table["ci_low"], table["ci_high"] = wilson_interval(table["granted"], table["n"])
    table.index.name = column
    return table


def fill_rates(df: pd.DataFrame) -> pd.Series:
    """Share of rows where each column has a value (empty strings and lists do not count)."""

    def has_value(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str | list | np.ndarray):
            return len(value) > 0
        return not pd.isna(value)

    return pd.Series({c: df[c].map(has_value).mean() for c in df.columns}).round(4)


# --- the baseline rule (section 2 of the report) -------------------------------

RULE_KEYS = ["wsa_case_symbol", "wsa_complaint_dismissed"]


def baseline_rule(train: pd.DataFrame, min_n: int = 100) -> pd.DataFrame:
    """Granted share per subject symbol x WSA ruling, learnt from labelled training rows.

    One row per combination seen in ``train``: ``n``, ``granted``, its own
    ``share``, and ``prediction``, which is the share itself if the combination
    has at least ``min_n`` rows and otherwise the share of its WSA ruling alone
    (``fallback`` is then True). Rows without a symbol or a ruling are not used.
    """
    rows = train.dropna(subset=RULE_KEYS)
    table = _rates(rows.groupby(RULE_KEYS, observed=True))
    by_ruling = rows.groupby("wsa_complaint_dismissed", observed=True)["label"].mean()
    # map, not .loc: the ruling is True/False, which .loc would read as a mask.
    ruling = table.index.get_level_values("wsa_complaint_dismissed").map(by_ruling)
    table["fallback"] = table["n"] < min_n
    table["prediction"] = table["share"].where(~table["fallback"], ruling.to_numpy())
    return table[["n", "granted", "share", "fallback", "prediction"]]


# --- the raw source ----------------------------------------------------------

# What an NSA cassation judgment reviews, read from the opening of its operative
# part ("... skargi kasacyjnej X od wyroku Wojewódzkiego Sądu Administracyjnego w ...").
# Checked in this order; the first match wins.
_REVIEWED = [
    ("WSA judgment", re.compile(r"(od|na) wyrok\w* wojewódzkiego sądu administracyjnego")),
    ("WSA order", re.compile(r"(od|na) postanowieni\w* wojewódzkiego sądu administracyjnego")),
    (
        "pre-2004 NSA judgment",
        re.compile(r"(od|na) wyrok\w* naczelnego sądu administracyjnego|ośrod\w* zamiejscow"),
    ),
    ("WSA, other wording", re.compile(r"wojewódzkiego sądu administracyjnego")),
]


def reviewed_ruling(sentence: str | None) -> str:
    """What an NSA cassation judgment reviews, from its operative part."""
    if not isinstance(sentence, str) or not sentence.strip():
        return "no operative part"
    text = " ".join(sentence.split()).lower()
    for name, pattern in _REVIEWED:
        if pattern.search(text):
            return name
    return "other"


# Some early WSA operative parts carry a note typed in after the appeal: at the
# start, "W dniu 19 maja 2006r. NSA II FSK 727/05 uchylił wyrok do ponownego
# rozpoznania W Y R O K ...", or at the end, "Na skutek skargi kasacyjnej ...
# Naczelny Sąd Administracyjny ... uchylił zaskarżony wyrok". It tells the NSA
# outcome, so it must not reach a model.
_HEADING = re.compile(r"W\s+Y\s+R\s+O\s+K|\bWYROK\s+W\s+IMIENIU")  # the heading, in capitals
# NSA by name, or a cassation docket number ("II FSK 462/05", "IFSK 1119/06").
_NSA = re.compile(r"\bNSA\b|Naczeln\w*\s+Sąd\w*\s+Administracyjn|[OFG]SK\s*\d+/\d+", re.I)
# A ruling in the past tense, including the typo "uchyli" and the participle "uchylony".
_PAST_RULING = re.compile(
    r"\b(uchylił|uchyliła|uchyli\b|uchylon|oddalił|oddaliła|umorzył|odrzucił)", re.I
)
# A note that the judgment became final ("ORZECZENIE STAŁO SIĘ PRAWOMOCNE").
_FINALITY = re.compile(r"prawomocn", re.I)
_TRAILING_NOTE = re.compile(
    r"\s*Na\s+skutek\s+skargi\s+kasacyjnej\b[^.]{0,120}?"
    r"(\bNSA\b|Naczeln\w*\s+Sąd\w*\s+Administracyjn)[\s\S]*$",
    re.I,
)
_NOTE_MAX_CHARS = 400


def _note_span(sentence: str) -> tuple[int, int] | None:
    heading = _HEADING.search(sentence[: _NOTE_MAX_CHARS + 20])
    if heading is not None and heading.start() > 0:
        before = sentence[: heading.start()]
        if (_NSA.search(before) and _PAST_RULING.search(before)) or _FINALITY.search(before):
            return 0, heading.start()
    trailing = _TRAILING_NOTE.search(sentence)
    return (trailing.start(), len(sentence)) if trailing else None


def nsa_note(sentence: str | None) -> str:
    """A note added after judgment day (NSA's ruling, finality) to a WSA operative part, or ''."""
    if not isinstance(sentence, str):
        return ""
    span = _note_span(sentence)
    return sentence[span[0] : span[1]] if span else ""


def strip_nsa_note(sentence: str | None) -> str | None:
    """The WSA operative part without a note added after judgment day (see ``nsa_note``)."""
    if not isinstance(sentence, str):
        return sentence
    span = _note_span(sentence)
    return sentence[: span[0]] + sentence[span[1] :] if span else sentence


# --- near-identical texts ----------------------------------------------------

# Digits and punctuation differ between judgments of one series (dates, amounts,
# docket numbers), so they are dropped before shingling.
_NOT_WORDS = re.compile(r"[\d\[\]\.\,\;\:\(\)\"„”'\-–/§]+")
_SPACES = re.compile(r"\s+")


def _minhash_params(n_hashes: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2**61, n_hashes, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, 2**61, n_hashes, dtype=np.uint64)
    return a, b


def minhash_signature(
    text: str | None, n_hashes: int = 32, max_chars: int = 20_000, seed: int = 1
) -> np.ndarray | None:
    """MinHash signature of the 32-byte shingles of a text's opening, or None if it is too short.

    The text is cut to ``max_chars``, lower-cased and stripped of digits and
    punctuation. A fixed 1/16 of the shingles is kept, so two signatures agree in
    a share of positions that estimates the Jaccard similarity of the two texts.
    """
    clean = _SPACES.sub(" ", _NOT_WORDS.sub(" ", (text or "")[:max_chars].lower())).strip()
    raw = clean.encode("utf-8")
    if len(raw) < 200:
        return None
    padded = np.frombuffer(raw + b"\0" * 7, dtype=np.uint8)
    words = np.lib.stride_tricks.sliding_window_view(padded, 8).copy().view(np.uint64).ravel()
    n = len(raw) - 24

    def rotate(x: np.ndarray, k: int) -> np.ndarray:
        return x << np.uint64(k) | x >> np.uint64(64 - k)

    with np.errstate(over="ignore"):
        shingles = (
            words[:n]
            ^ rotate(words[8 : n + 8], 7)
            ^ rotate(words[16 : n + 16], 13)
            ^ rotate(words[24 : n + 24], 29)
        )
        shingles = shingles[(shingles * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(60) == 0]
        if len(shingles) < 8:
            return None
        a, b = _minhash_params(n_hashes, seed)
        return (np.multiply.outer(shingles, a) + b).min(axis=0)


def near_duplicate_groups(
    signatures: list[np.ndarray | None], bands: int = 8, threshold: float = 0.8
) -> np.ndarray:
    """Group ids joining texts whose signatures agree in at least ``threshold`` of positions.

    Candidates are texts that share one band of the signature (locality-sensitive
    hashing); a text without a signature forms a group of its own. Very large
    buckets (over 2,000 texts, boilerplate) are skipped.
    """
    n = len(signatures)
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    have = [i for i, sig in enumerate(signatures) if sig is not None]
    if not have:
        return parent
    width = len(signatures[have[0]]) // bands
    for band in range(bands):
        buckets: dict[bytes, list[int]] = {}
        for i in have:
            key = signatures[i][band * width : (band + 1) * width].tobytes()
            buckets.setdefault(key, []).append(i)
        for members in buckets.values():
            if len(members) < 2 or len(members) > 2000:
                continue
            first = members[0]
            for other in members[1:]:
                if (signatures[first] == signatures[other]).mean() >= threshold:
                    parent[find(first)] = find(other)
    return np.array([find(i) for i in range(n)])


def load_source(ids: Iterable[str], columns: list[str], raw: Path | None = None) -> pd.DataFrame:
    """Records of the raw source with the given ``judgment_id`` values (needs ``nsa-download``)."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    source = ds.dataset((raw or config.NSA_RAW_DIR) / "data", format="parquet")
    wanted = ds.field("judgment_id").isin(pa.array(list(ids), type=pa.string()))
    return source.to_table(columns=columns, filter=wanted).to_pandas()


# --- coverage against official statistics ----------------------------------

OFFICIAL_STATISTICS = config.REPO_ROOT / "docs" / "sources" / "nsa-annual-reports-cassation.csv"

# Court names in the source (locative case) -> names in NSA's annual reports.
_COURT_CITY = {
    "Białymstoku": "Białystok",
    "Bydgoszczy": "Bydgoszcz",
    "Gdańsku": "Gdańsk",
    "Gliwicach": "Gliwice",
    "Gorzowie Wlkp.": "Gorzów Wlkp.",
    "Kielcach": "Kielce",
    "Krakowie": "Kraków",
    "Lublinie": "Lublin",
    "Łodzi": "Łódź",
    "Olsztynie": "Olsztyn",
    "Opolu": "Opole",
    "Poznaniu": "Poznań",
    "Rzeszowie": "Rzeszów",
    "Szczecinie": "Szczecin",
    "Warszawie": "Warszawa",
    "Wrocławiu": "Wrocław",
}


def court_city(wsa_court: str) -> str | None:
    """City of a voivodeship administrative court, as NSA's annual reports name it."""
    match = re.fullmatch(r"Wojewódzki Sąd Administracyjny we? (.+)", wsa_court.strip())
    return _COURT_CITY.get(match.group(1)) if match else None


def official_coverage(df: pd.DataFrame, official: pd.DataFrame | None = None) -> pd.DataFrame:
    """Dataset rows against NSA's published counts, per year of the NSA ruling and WSA court.

    ``official`` holds, per ``report_year`` and ``wsa``, the cassation appeals NSA
    granted and dismissed (default: the transcribed annual reports). Only the
    granted and dismissed counts are compared: the reports count disposals in
    other ways inconsistently between their text and tables.
    """
    if official is None:
        official = pd.read_csv(OFFICIAL_STATISTICS)
    rows = df.assign(report_year=df["nsa_date"].dt.year, wsa=df["wsa_court"].map(court_city))
    counts = (
        rows.groupby(["report_year", "wsa", "nsa_outcome"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["granted", "dismissed", "mixed"], fill_value=0)
        .add_prefix("dataset_")
    )
    out = official.set_index(["report_year", "wsa"])[["granted", "dismissed"]].add_prefix(
        "official_"
    )
    out = out.join(counts, how="left").fillna(0).astype("int64")
    out["coverage"] = (out["dataset_granted"] + out["dataset_dismissed"]) / (
        out["official_granted"] + out["official_dismissed"]
    )
    out["coverage_granted"] = out["dataset_granted"] / out["official_granted"]
    out["coverage_dismissed"] = out["dataset_dismissed"] / out["official_dismissed"]
    out["official_share"] = out["official_granted"] / (
        out["official_granted"] + out["official_dismissed"]
    )
    out["dataset_share"] = out["dataset_granted"] / (
        out["dataset_granted"] + out["dataset_dismissed"]
    )
    return out


def fill_rates_by(df: pd.DataFrame, columns: list[str], by: str) -> pd.DataFrame:
    """Share of rows with a value in each of ``columns``, per group of ``by``."""
    return pd.DataFrame({key: fill_rates(part[columns]) for key, part in df.groupby(by)}).T


# --- plots -------------------------------------------------------------------


def _percent(value: float, _: Any = None) -> str:
    return f"{value:.0%}"


def plot_granted(table: pd.DataFrame, title: str, baseline: float | None = None) -> Figure:
    """Horizontal bars of the granted share per group of a ``granted_by`` table.

    Whiskers are 95% intervals; ``n`` is printed after each bar. ``baseline``
    draws a reference line, usually the share over all rows.
    """
    t = table.iloc[::-1]
    names = [" / ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in t.index]
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(t) + 1.3))
    ax.barh(names, t["share"], color=BLUE, height=0.62)
    errors = [t["share"] - t["ci_low"], t["ci_high"] - t["share"]]
    ax.errorbar(t["share"], names, xerr=errors, fmt="none", ecolor="#191919", lw=1)
    # One column of counts to the right of every bar and of the baseline.
    edge = max(float(t["ci_high"].max()), baseline or 0.0)
    for y, n in enumerate(t["n"]):
        ax.text(edge * 1.03, y, f"n = {n:,}", va="center", fontsize=8, color=INK_MUTED)
    xlabel = "share of cassation appeals granted"
    if baseline is not None:
        ax.axvline(baseline, color=ORANGE, lw=1.4, ls="--")
        # In the axis label, not a second title, so a long title cannot overlap it.
        xlabel += f"\n(dashed line: all rows, {baseline:.1%})"
    ax.set_xlim(0, edge * 1.22)
    ax.xaxis.set_major_formatter(_percent)
    ax.grid(axis="x")
    ax.grid(False, axis="y")
    ax.set_title(title, pad=12)
    ax.set_xlabel(xlabel)
    fig.tight_layout()
    return fig


def plot_by_year(df: pd.DataFrame, title: str, year: str = "wsa_year") -> Figure:
    """Two panels on a shared time axis: rows per year and granted share per year."""
    t = granted_by(df, year)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True)
    top.bar(t.index, t["n"], color=BLUE, width=0.7)
    top.set_title(title, pad=12)
    top.set_ylabel("rows")
    top.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    bottom.fill_between(t.index, t["ci_low"], t["ci_high"], color=BLUE, alpha=0.18, lw=0)
    bottom.plot(t.index, t["share"], color=BLUE, lw=2, marker="o", ms=4)
    bottom.set_ylim(0, max(0.4, float(t["ci_high"].max()) * 1.1))
    bottom.yaxis.set_major_formatter(_percent)
    bottom.set_ylabel("granted share")
    bottom.set_xlabel(year.replace("_", " "))
    bottom.set_xticks(t.index[:: -(-len(t) // 11)])  # at most 11 labels
    fig.tight_layout()
    return fig


def plot_distribution(df: pd.DataFrame, column: str, title: str, log: bool = True) -> Figure:
    """Distribution of a numeric column for dismissed and for granted appeals.

    Drawn as two outlined density curves on one axis, so neither hides the other.
    """
    values = df[column].astype(float)
    values = values[values > 0] if log else values.dropna()
    low, high = values.quantile([0.001, 0.999])
    edges = np.geomspace(low, high, 60) if log else np.linspace(low, high, 60)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for label, name, color in ((0, "dismissed", BLUE), (1, "granted", ORANGE)):
        part = values[df.loc[values.index, "label"] == label]
        ax.hist(part, bins=edges, density=True, histtype="step", lw=2, color=color, label=name)
    if log:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.xaxis.set_minor_formatter(lambda v, _: f"{v:,.0f}" if str(v)[0] in "25" else "")
    ax.legend()
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(title, pad=12)
    ax.set_xlabel(column.replace("_", " ") + (" (log scale)" if log else ""))
    ax.set_ylabel("density")
    fig.tight_layout()
    return fig


# --- saving ------------------------------------------------------------------


def save_table(table: pd.DataFrame, name: str, sha256: str, results: Path | None = None) -> Path:
    """Write a table to ``results/<name>.csv`` with the dataset hash it was computed on."""
    path = (results or config.RESULTS_DIR) / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.reset_index().assign(dataset_sha256=sha256).to_csv(path, index=False, lineterminator="\n")
    return path


def save_figure(fig: Figure, name: str, figures: Path | None = None) -> Path:
    """Write a figure to ``docs/img/<name>.png``."""
    path = (figures or config.FIGURES_DIR) / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    return path

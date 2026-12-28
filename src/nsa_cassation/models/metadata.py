"""The metadata model: logistic regression on structured facts about the WSA judgment.

Step 3 of the analysis plan (section 2 of the report). Inputs are the WSA
ruling, the subject of the case, court, repertory, challenged authority, panel
size, a dissenting opinion, whether there is a headnote, keywords, cited
statutes, lengths, time in court and year, all derived from ``wsa_*`` columns.
Judges' names are an optional group (``include=("judges",)``), off by default.
``nsa_*`` columns (including ``nsa_chamber``) are never used.

Typical use::

    df = metadata.load_model_frame()
    X = metadata.features(df)
    model = metadata.build_pipeline(C=0.1).fit(X[train], y[train])
    p = model.predict_proba(X[validation])[:, 1]

Inputs come in named groups (``GROUPS``), so a variant of the model is the
full model without some groups, e.g. ``exclude=("keywords", "legal_bases")``
for the refit the report requires.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from nsa_cassation import eda

MISSING = "missing"
MIN_COUNT = 50  # categories and list items rarer than this in training are grouped

# Columns of ``features`` by input group and kind. ``categorical`` columns are
# one-hot encoded, ``multi`` columns hold lists and are multi-hot encoded,
# ``numeric`` columns are standardised and ``flags`` are 0/1 as they are.
# ``backoff`` is a pair (fine, coarse): one-hot of the fine value where it is
# frequent enough, else of the coarse value, so each row falls in one column.
GROUPS: dict[str, dict[str, list[str]]] = {
    # Only whether the WSA dismissed the complaint, as in the rule baseline. The
    # wording of the ruling (1,000+ variants, partly a court's own style) is text
    # and is left to the text model.
    "ruling": {"categorical": ["wsa_complaint_dismissed"]},
    # The symbol is the code's first three digits, so code and symbol are one
    # input: the code, or its symbol where the code is rare. The secondary code
    # (15% of cases) records the kind of act challenged, e.g. a council resolution.
    "subject": {
        "backoff": ["wsa_case_code", "wsa_case_symbol"],
        "categorical": ["wsa_secondary_code", "wsa_ruling_x_symbol"],
    },
    "venue": {"categorical": ["wsa_court_short", "wsa_repertory"]},
    "authority": {"categorical": ["wsa_challenged_authority"]},
    "panel": {"categorical": ["wsa_panel_size"], "flags": ["wsa_has_dissent"]},
    "thesis": {"flags": ["wsa_has_thesis"]},
    # Keywords and cited statutes are missing together (all but 1 of 123,487
    # training rows from 2008), so one flag marks a record that was not indexed.
    "keywords": {"multi": ["wsa_keywords"], "flags": ["wsa_keywords_missing"]},
    "legal_bases": {"multi": ["wsa_laws"], "numeric": ["wsa_log_legal_bases"]},
    "lengths": {
        "numeric": ["wsa_log_days_in_court", "wsa_log_reasons_chars", "wsa_log_sentence_chars"]
    },
    "year": {"numeric": ["wsa_year"]},
    # Optional, off unless asked for (``include=("judges",)``), so the models
    # with and without the panel can be compared. Rating judges is not a goal.
    "judges": {
        "categorical": ["wsa_judge_rapporteur", "wsa_presiding_judge"],
        "multi": ["wsa_panel"],
    },
}
OPTIONAL_GROUPS = ("judges",)
JUDGE_COLUMNS = ("wsa_judge_rapporteur", "wsa_presiding_judge", "wsa_panel")
KINDS = ["backoff", "categorical", "multi", "numeric", "flags"]

# Variants compared on the validation data: name -> groups left out.
VARIANTS: dict[str, tuple[str, ...]] = {
    "full": (),
    "no_year": ("year",),
    "no_keywords_legal_bases": ("keywords", "legal_bases"),
}


# --- loading and features ------------------------------------------------------


def load_model_frame(path: Path | None = None) -> pd.DataFrame:
    """Labelled rows with the derived columns of ``eda.add_features`` and three text facts.

    Reads the operative part, the dissenting opinion and the headnote only to
    compute ``wsa_sentence_chars`` (after ``eda.strip_nsa_note``),
    ``wsa_has_dissent`` and ``wsa_has_thesis``, then drops the texts.
    """
    path = path or eda.find_dataset()
    names = pq.read_schema(path).names
    wanted = [c for c in names if c not in eda.TEXT_COLUMNS]
    texts = ["wsa_sentence", "wsa_dissenting_opinion", "wsa_thesis"]
    df = eda.load_dataset(path, columns=[*wanted, *texts])
    df = eda.labelled(eda.add_features(df))
    df["wsa_sentence_chars"] = df["wsa_sentence"].map(eda.strip_nsa_note).str.strip().str.len()
    df["wsa_has_dissent"] = df["wsa_dissenting_opinion"].fillna("").str.strip().ne("")
    df["wsa_has_thesis"] = df["wsa_thesis"].fillna("").str.strip().ne("")
    return df.drop(columns=texts)


_CONSOLIDATED = re.compile(r"\s*-?\s*(tekst\s+jedn\w*|t\.\s*jedn\w*|t\.\s*j|tj)\.?\s*$", re.I)
_PUNCT = re.compile(r"[\s.\-–]+")


def normalise_law(law: str | None) -> str | None:
    """Name of a statute without "consolidated text" suffixes and punctuation, in lower case.

    ``Ustawa z dnia 29 sierpnia 1997 r. - Ordynacja podatkowa - tekst jedn.`` and
    ``Ustawa z dnia 29 sierpnia 1997 r. Ordynacja podatkowa - t.j.`` both become
    ``ustawa z dnia 29 sierpnia 1997 r ordynacja podatkowa``.
    """
    if not isinstance(law, str) or not law.strip():
        return None
    name = _CONSOLIDATED.sub("", law.strip())
    return _PUNCT.sub(" ", name).strip().lower() or None


_HYPHEN = re.compile(r"\s*-\s*")
_SPACES = re.compile(r"\s+")


def normalise_judge(name: object) -> str | None:
    """A judge's name without stray dots, spaces around hyphens or case differences.

    ``Anna Juszczyk - Wiśniewska`` and ``anna juszczyk-wiśniewska`` both become
    ``anna juszczyk-wiśniewska``; ``Krystyna Józefczyk.`` loses its dot.
    """
    if not isinstance(name, str):
        return None
    name = _HYPHEN.sub("-", name.strip().rstrip(".").strip())
    return _SPACES.sub(" ", name).lower() or None


def _panel(judges: object) -> list[str]:
    return sorted({n for n in map(normalise_judge, _as_list(judges)) if n})


def _as_list(value: object) -> list:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return list(value)


def secondary_code(case_type: object) -> str:
    """Subject code of the second case-type entry, ``none`` if there is none.

    The first entry gives ``wsa_case_code``; a second one, when present, says
    what kind of act was challenged (e.g. ``6391`` for a council resolution).
    """
    entries = _as_list(case_type)
    main = eda.case_code(entries[:1])
    codes = (eda.case_code([entry]) for entry in entries[1:])
    others = sorted({c for c in codes if c and c != main})
    return "|".join(others) or "none"


def _laws(legal_bases: object) -> list[str]:
    names = (normalise_law(b.get("law")) for b in _as_list(legal_bases) if b is not None)
    return sorted({n for n in names if n})


def _panel_size(judges: object) -> str:
    if judges is None or (isinstance(judges, float) and np.isnan(judges)):
        return MISSING
    n = len(judges)
    return str(n) if n in (1, 3) else "other"


def _category(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna(MISSING).astype(object)


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Model inputs of every row, derived from ``wsa_*`` columns only.

    Expects the columns of ``eda.add_features`` and of ``load_model_frame``.
    Missing values of categorical inputs become the level ``missing``.
    """
    used = [
        "wsa_complaint_dismissed",
        "wsa_case_symbol",
        "wsa_case_code",
        "wsa_case_type",
        "wsa_court_short",
        "wsa_repertory",
        "wsa_challenged_authority",
        "wsa_judges",
        "wsa_judge_rapporteur",
        "wsa_presiding_judge",
        "wsa_has_dissent",
        "wsa_has_thesis",
        "wsa_keywords",
        "wsa_legal_bases",
        "wsa_days_in_court",
        "wsa_reasons_chars",
        "wsa_sentence_chars",
        "wsa_year",
    ]
    leaked = [c for c in used if not c.startswith("wsa_")]
    assert not leaked, f"non-WSA columns used as inputs: {leaked}"

    out = pd.DataFrame(index=df.index)
    dismissed = _category(df["wsa_complaint_dismissed"])
    symbol = _category(df["wsa_case_symbol"])
    out["wsa_complaint_dismissed"] = dismissed
    out["wsa_case_code"] = _category(df["wsa_case_code"])
    out["wsa_case_symbol"] = symbol
    out["wsa_secondary_code"] = df["wsa_case_type"].map(secondary_code)
    out["wsa_ruling_x_symbol"] = dismissed + "|" + symbol
    out["wsa_court_short"] = _category(df["wsa_court_short"])
    out["wsa_repertory"] = _category(df["wsa_repertory"])
    out["wsa_challenged_authority"] = _category(df["wsa_challenged_authority"])
    out["wsa_panel_size"] = df["wsa_judges"].map(_panel_size)
    out["wsa_has_dissent"] = df["wsa_has_dissent"].astype(int)
    out["wsa_has_thesis"] = df["wsa_has_thesis"].astype(int)
    out["wsa_keywords"] = df["wsa_keywords"].map(lambda v: sorted(set(_as_list(v))))
    out["wsa_keywords_missing"] = out["wsa_keywords"].map(len).eq(0).astype(int)
    out["wsa_laws"] = df["wsa_legal_bases"].map(_laws)
    n_bases = df["wsa_legal_bases"].map(lambda v: len(_as_list(v)))
    out["wsa_log_legal_bases"] = np.log1p(n_bases).astype(float)
    out["wsa_log_days_in_court"] = np.log1p(df["wsa_days_in_court"].clip(lower=0).astype(float))
    out["wsa_log_reasons_chars"] = np.log1p(df["wsa_reasons_chars"].astype(float))
    out["wsa_log_sentence_chars"] = np.log1p(df["wsa_sentence_chars"].astype(float))
    out["wsa_year"] = df["wsa_year"].astype(float)
    for col in ("wsa_judge_rapporteur", "wsa_presiding_judge"):
        out[col] = _category(df[col].map(normalise_judge))
    out["wsa_panel"] = df["wsa_judges"].map(_panel)
    return out


# --- encoding and the model ----------------------------------------------------


class MultiHot(BaseEstimator, TransformerMixin):
    """Multi-hot encoding of a column of lists, keeping items seen at least ``min_count`` times.

    A last column, ``<column>:rare``, is 1 for rows with at least one item that
    has no column of its own (rarer in training, or new).
    """

    def __init__(self, min_count: int = MIN_COUNT) -> None:
        self.min_count = min_count

    def fit(self, X: pd.Series | pd.DataFrame, y: object = None) -> MultiHot:
        """Learn the items that are frequent enough."""
        counts = Counter(item for items in _column(X) for item in items)
        self.items_ = sorted(i for i, n in counts.items() if n >= self.min_count)
        self.index_ = {item: k for k, item in enumerate(self.items_)}
        self.feature_name_ = _column(X).name or "items"
        return self

    def transform(self, X: pd.Series | pd.DataFrame) -> sparse.csr_matrix:
        """Sparse 0/1 matrix: one column per kept item, then the ``rare`` column."""
        rare = len(self.items_)
        cells = set()
        for r, items in enumerate(_column(X)):
            for item in items:
                cells.add((r, self.index_.get(item, rare)))
        rows = [r for r, _ in cells]
        cols = [k for _, k in cells]
        data = np.ones(len(cells), dtype=float)
        shape = (len(X), rare + 1)
        return sparse.csr_matrix((data, (rows, cols)), shape=shape)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """``<column>=<item>`` for every kept item, then ``<column>:rare``."""
        names = [f"{self.feature_name_}={i}" for i in self.items_] + [f"{self.feature_name_}:rare"]
        return np.array(names, dtype=object)


class BackOff(BaseEstimator, TransformerMixin):
    """One column from a (fine, coarse) pair: the fine value if frequent enough, else the coarse.

    A code seen fewer than ``min_count`` times in training becomes
    ``<coarse> other``, so ``6119`` falls back to ``611 other``; the result is
    then one-hot encoded and each row lands in exactly one column.
    """

    def __init__(self, min_count: int = MIN_COUNT) -> None:
        self.min_count = min_count

    def fit(self, X: pd.DataFrame, y: object = None) -> BackOff:
        """Learn the fine values that are frequent enough."""
        counts = X.iloc[:, 0].value_counts()
        self.kept_ = set(counts.index[counts >= self.min_count])
        self.feature_name_ = X.columns[0]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """The fine value where kept, else ``<coarse> other``; ``missing`` stays."""
        fine, coarse = X.iloc[:, 0], X.iloc[:, 1]
        kept = fine.isin(self.kept_) | fine.eq(MISSING)
        value = fine.where(kept, coarse.astype(str) + " other")
        return pd.DataFrame({self.feature_name_: value.astype(object)}, index=X.index)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """The name of the fine column."""
        return np.array([self.feature_name_], dtype=object)


def _column(X: pd.Series | pd.DataFrame) -> pd.Series:
    return X.iloc[:, 0] if isinstance(X, pd.DataFrame) else X


def columns(exclude: Iterable[str] = (), include: Iterable[str] = ()) -> dict[str, list[str]]:
    """Input columns by kind: the default groups except ``exclude``, plus optional ``include``."""
    unknown = (set(exclude) | set(include)) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown input groups: {sorted(unknown)}")
    out: dict[str, list[str]] = {kind: [] for kind in KINDS}
    for name, group in GROUPS.items():
        wanted = name in include if name in OPTIONAL_GROUPS else name not in exclude
        if wanted:
            for kind in KINDS:
                out[kind] += group.get(kind, [])
    return out


def build_pipeline(
    C: float = 1.0,
    exclude: Iterable[str] = (),
    min_count: int = MIN_COUNT,
    include: Iterable[str] = (),
    judge_min_count: int | None = None,
) -> Pipeline:
    """Encoder and L2-regularised logistic regression for the given input groups.

    ``judge_min_count`` is the threshold for judges' names (default ``min_count``).
    """
    cols = columns(exclude, include)
    transformers: list[tuple] = []

    def onehot(n: int = min_count) -> OneHotEncoder:
        return OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=n, sparse_output=True
        )

    judge_n = min_count if judge_min_count is None else judge_min_count
    judges = [c for c in cols["categorical"] if c in JUDGE_COLUMNS]
    cols["categorical"] = [c for c in cols["categorical"] if c not in JUDGE_COLUMNS]
    if judges:
        transformers.append(("judges", onehot(judge_n), judges))

    if cols["backoff"]:
        backoff = make_pipeline(BackOff(min_count), onehot())
        transformers.append(("backoff", backoff, cols["backoff"]))
    if cols["categorical"]:
        transformers.append(("categorical", onehot(), cols["categorical"]))
    for col in cols["multi"]:
        n = judge_n if col in JUDGE_COLUMNS else min_count
        transformers.append((col, MultiHot(n), col))
    if cols["numeric"]:
        numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        transformers.append(("numeric", numeric, cols["numeric"]))
    if cols["flags"]:
        transformers.append(("flags", "passthrough", cols["flags"]))
    encoder = ColumnTransformer(transformers, sparse_threshold=1.0)
    # sklearn 1.10 replaced C with alpha = 1 / C; the report speaks of C.
    model = LogisticRegression(alpha=1 / C, max_iter=5000)
    return Pipeline([("encode", encoder), ("model", model)])


def coefficients(pipeline: Pipeline) -> pd.DataFrame:
    """Coefficient of every encoded input, largest effect first."""
    names = pipeline.named_steps["encode"].get_feature_names_out()
    coef = pipeline.named_steps["model"].coef_.ravel()
    table = pd.DataFrame({"feature": names, "coefficient": coef})
    table["odds_ratio"] = np.exp(table["coefficient"])
    order = table["coefficient"].abs().sort_values(ascending=False).index
    return table.loc[order].reset_index(drop=True)


def grid(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    y_valid: np.ndarray,
    Cs: Sequence[float],
    variants: dict[str, tuple[str, ...]] | None = None,
) -> pd.DataFrame:
    """Validation AUC, average precision and Brier score for every variant and ``C``."""
    from nsa_cassation import evaluation

    rows = []
    for name, exclude in (variants or VARIANTS).items():
        for C in Cs:
            model = build_pipeline(C=C, exclude=exclude).fit(X_train, y_train)
            p = model.predict_proba(X_valid)[:, 1]
            n_inputs = len(model.named_steps["encode"].get_feature_names_out())
            scored = evaluation.scores(y_valid, p)
            rows.append({"variant": name, "C": C, "inputs": n_inputs, **scored})
    return pd.DataFrame(rows)


def choose_C(table: pd.DataFrame, tolerance: float = 0.001) -> pd.DataFrame:
    """Per variant, the smallest ``C`` (strongest penalty) within ``tolerance`` of the best AUC.

    Validation AUC is nearly flat over a wide range of ``C``; among values that
    are practically equal, the simpler model is preferred.
    """
    best = table.groupby("variant")["auc"].transform("max")
    near = table[table["auc"] >= best - tolerance]
    return near.sort_values("C").groupby("variant", sort=False).head(1).set_index("variant")


def group_importance(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_valid: pd.DataFrame,
    y_valid: np.ndarray,
    C: float,
) -> pd.DataFrame:
    """Validation AUC without each input group, and with that group alone.

    Coefficients of overlapping inputs share one effect between them, so the
    loss of AUC when a group is left out says more about what the model needs.
    """
    from nsa_cassation import evaluation

    def auc(exclude: Iterable[str]) -> float:
        model = build_pipeline(C=C, exclude=exclude).fit(X_train, y_train)
        return evaluation.scores(y_valid, model.predict_proba(X_valid)[:, 1])["auc"]

    full = auc(())
    rows = []
    default = [g for g in GROUPS if g not in OPTIONAL_GROUPS]
    for group in default:
        without = auc((group,))
        alone = auc(tuple(g for g in default if g != group))
        rows.append(
            {"group": group, "auc_without": without, "auc_lost": full - without, "auc_alone": alone}
        )
    table = pd.DataFrame(rows).set_index("group").sort_values("auc_lost", ascending=False)
    table.attrs["auc_full"] = full
    return table


def rolling_check(
    df: pd.DataFrame,
    X: pd.DataFrame,
    variants: dict[str, dict],
    years: Sequence[int] = (2016, 2017, 2018),
    start: int = 2008,
    Cs: Sequence[float] = (0.01, 0.03, 0.1),
) -> pd.DataFrame:
    """Validation AUC of each variant per year, trained on ``start`` to the year before.

    ``variants`` maps a name to keyword arguments of ``build_pipeline``
    (``exclude``, ``include``). Each fold also scores the rule learnt on the
    same years. Only years before the test period may be given.
    """
    from nsa_cassation import evaluation

    assert max(years) <= 2018, "folds must not reach the test period"
    y = df["label"].to_numpy()
    year = df["wsa_year"].to_numpy()
    rows = []
    for valid_year in years:
        fit = (year >= start) & (year < valid_year)
        valid = year == valid_year
        rule = evaluation.rule_predictions(df[fit], df[valid])
        rule_auc = evaluation.scores(y[valid], rule)["auc"]
        for name, kwargs in variants.items():
            for C in Cs:
                model = build_pipeline(C=C, **kwargs).fit(X[fit], y[fit])
                p = model.predict_proba(X[valid])[:, 1]
                auc = evaluation.scores(y[valid], p)["auc"]
                rows.append(
                    {
                        "year": valid_year,
                        "variant": name,
                        "C": C,
                        "auc": auc,
                        "auc_rule": rule_auc,
                        "train_rows": int(fit.sum()),
                        "valid_rows": int(valid.sum()),
                    }
                )
    return pd.DataFrame(rows)


def recency_check(
    df: pd.DataFrame,
    X: pd.DataFrame,
    C: float,
    years: Sequence[int] = (2016, 2017, 2018),
    start: int = 2008,
) -> pd.DataFrame:
    """AUC on each year, trained up to one year before it or two: does the latest year help?

    Mimics fitting the final model on training plus validation: for target year
    ``Y``, ``last_year`` trains on ``start`` to ``Y - 1`` and ``year_before`` on
    ``start`` to ``Y - 2``. The rule is learnt from the same years.
    """
    from nsa_cassation import evaluation

    assert max(years) <= 2018, "folds must not reach the test period"
    y = df["label"].to_numpy()
    year = df["wsa_year"].to_numpy()
    rows = []
    for target in years:
        valid = year == target
        for name, end in (("year_before", target - 2), ("last_year", target - 1)):
            fit = (year >= start) & (year <= end)
            model = build_pipeline(C=C).fit(X[fit], y[fit])
            auc = evaluation.scores(y[valid], model.predict_proba(X[valid])[:, 1])["auc"]
            rule = evaluation.rule_predictions(df[fit], df[valid])
            rows.append(
                {
                    "year": target,
                    "trained_to": end,
                    "training": name,
                    "train_rows": int(fit.sum()),
                    "auc": auc,
                    "auc_rule": evaluation.scores(y[valid], rule)["auc"],
                }
            )
    table = pd.DataFrame(rows)
    table["gain_over_rule"] = table["auc"] - table["auc_rule"]
    return table


_ARTICLE = re.compile(r"\s*art\.?\s*(\d+)", re.I)


def cited_articles(legal_bases: object, law: str) -> set[int]:
    """Article numbers cited from statutes whose name contains ``law`` (case ignored)."""
    out = set()
    for basis in _as_list(legal_bases):
        if basis is None or law.lower() not in (basis.get("law") or "").lower():
            continue
        match = _ARTICLE.match(basis.get("article") or "")
        if match:
            out.add(int(match.group(1)))
    return out


# --- overlap between inputs ----------------------------------------------------


def discretised(X: pd.DataFrame, min_count: int = MIN_COUNT, bins: int = 10) -> pd.DataFrame:
    """Every input column of ``features`` as categories, to measure overlap between inputs.

    Lists become their sorted combination, numbers their deciles, and values
    rarer than ``min_count`` the level ``rare``.
    """
    out = pd.DataFrame(index=X.index)
    for col in X.columns:
        values = X[col]
        if values.map(lambda v: isinstance(v, list)).any():
            values = values.map(lambda v: " + ".join(sorted(v)) if v else "none")
        elif pd.api.types.is_float_dtype(values) and values.nunique() > bins:
            values = pd.qcut(values, bins, duplicates="drop").astype(str)
        values = values.astype(str)
        counts = values.map(values.value_counts())
        out[col] = values.where(counts >= min_count, "rare")
    return out


def _entropy(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum())


def associations(D: pd.DataFrame) -> pd.DataFrame:
    """Overlap of every pair of categorical columns: Cramér's V and the uncertainty coefficients.

    ``cramers_v`` is bias-corrected (Bergsma 2013) and symmetric, 0 for
    independent columns and 1 for a one-to-one map. ``u_a_given_b`` is the share
    of the entropy of ``a`` that ``b`` explains (Theil's U): 1 means ``b``
    determines ``a``, as a code determines its symbol.
    """
    rows = []
    cols = list(D.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            table = pd.crosstab(D[a], D[b]).to_numpy(dtype=float)
            n = table.sum()
            r, k = table.shape
            expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / n
            phi2 = ((table - expected) ** 2 / expected).sum() / n
            phi2 = max(0.0, phi2 - (r - 1) * (k - 1) / (n - 1))
            r_c, k_c = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
            denom = min(r_c - 1, k_c - 1)
            h_a, h_b = _entropy(table.sum(1)), _entropy(table.sum(0))
            h_ab = _entropy(table.ravel())
            mutual = h_a + h_b - h_ab
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "cramers_v": float(np.sqrt(phi2 / denom)) if denom > 0 else np.nan,
                    "u_a_given_b": mutual / h_a if h_a > 0 else np.nan,
                    "u_b_given_a": mutual / h_b if h_b > 0 else np.nan,
                }
            )
    return pd.DataFrame(rows).sort_values("cramers_v", ascending=False, ignore_index=True)

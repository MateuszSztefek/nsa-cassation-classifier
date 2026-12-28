"""Scoring predicted probabilities: metrics, cluster-bootstrap intervals, calibration.

Every model of the project is scored with these functions, so a difference
between two models is never a difference in how they were measured. The rules
come from section 2 of the report: AUC is the primary metric, average precision
and the Brier score are secondary, and 95% intervals resample whole
court-months because rulings of one court in one month are not independent.

Typical use, with predictions of several models for the same rows::

    preds = {"rule": p_rule, "metadata": p_meta}
    clusters = evaluation.court_month(test)
    evaluation.compare(test["label"], preds, clusters, reference="rule")
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from nsa_cassation import eda

METRICS = ["auc", "average_precision", "brier"]


def scores(y: np.ndarray, p: np.ndarray, weight: np.ndarray | None = None) -> dict[str, float]:
    """AUC, average precision and Brier score of probabilities ``p`` for labels ``y``."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    return {
        "auc": float(roc_auc_score(y, p, sample_weight=weight)),
        "average_precision": float(average_precision_score(y, p, sample_weight=weight)),
        "brier": float(np.average((p - y) ** 2, weights=weight)),
    }


def court_month(df: pd.DataFrame) -> np.ndarray:
    """Cluster id of each row: its WSA court and the month of the WSA judgment."""
    month = pd.to_datetime(df["wsa_date"]).dt.to_period("M").astype(str)
    return (df["wsa_court"].astype(str) + "|" + month).to_numpy()


def bootstrap(
    y: np.ndarray,
    preds: Mapping[str, np.ndarray],
    clusters: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Metrics of every model on ``n_boot`` resamples of whole clusters.

    One row per resample and model. All models are scored on the same
    resamples, so differences between them can be read off row by row.
    """
    y = np.asarray(y, dtype=int)
    codes, uniques = pd.factorize(np.asarray(clusters))
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_boot):
        drawn = rng.integers(0, len(uniques), len(uniques))
        # Weight of a row = how often its cluster was drawn.
        weight = np.bincount(drawn, minlength=len(uniques))[codes].astype(float)
        for name, p in preds.items():
            rows.append({"replicate": b, "model": name, **scores(y, p, weight)})
    return pd.DataFrame(rows)


def compare(
    y: np.ndarray,
    preds: Mapping[str, np.ndarray],
    clusters: np.ndarray,
    reference: str | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Each model's metrics with 95% cluster-bootstrap intervals.

    With ``reference``, also the difference of each metric from that model
    (``model - reference``) with a paired interval from the same resamples.
    """
    point = pd.DataFrame({name: scores(y, p) for name, p in preds.items()}).T
    boot = bootstrap(y, preds, clusters, n_boot=n_boot, seed=seed)
    wide = boot.pivot(index="replicate", columns="model", values=METRICS)
    out = pd.DataFrame(index=pd.Index(list(preds), name="model"))
    for metric in METRICS:
        out[metric] = point[metric]
        out[f"{metric}_low"] = wide[metric].quantile(0.025)
        out[f"{metric}_high"] = wide[metric].quantile(0.975)
    if reference is not None:
        for metric in METRICS:
            diff = wide[metric].sub(wide[metric][reference], axis=0)
            out[f"{metric}_diff"] = point[metric] - point.loc[reference, metric]
            out[f"{metric}_diff_low"] = diff.quantile(0.025)
            out[f"{metric}_diff_high"] = diff.quantile(0.975)
    out.insert(0, "n", len(y))
    out.insert(1, "granted", int(np.sum(y)))
    return out


def by_group(y: np.ndarray, preds: Mapping[str, np.ndarray], groups: np.ndarray) -> pd.DataFrame:
    """Metrics of every model within each group (groups with one class only get no AUC)."""
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups)
    rows = []
    for g in pd.unique(groups):
        mask = groups == g
        yg = y[mask]
        for name, p in preds.items():
            row = {"group": g, "model": name, "n": int(mask.sum()), "granted": int(yg.sum())}
            if 0 < yg.sum() < len(yg):
                row.update(scores(yg, np.asarray(p)[mask]))
            rows.append(row)
    return pd.DataFrame(rows).set_index(["group", "model"]).sort_index()


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Mean prediction against observed granted share in quantile bins of ``p``."""
    frame = pd.DataFrame({"y": np.asarray(y, dtype=int), "p": np.asarray(p, dtype=float)})
    frame["bin"] = pd.qcut(frame["p"], bins, labels=False, duplicates="drop")
    table = frame.groupby("bin").agg(n=("y", "size"), granted=("y", "sum"), predicted=("p", "mean"))
    table["observed"] = table["granted"] / table["n"]
    low, high = eda.wilson_interval(table["granted"], table["n"])
    table["ci_low"], table["ci_high"] = low, high
    return table


def plot_calibration(tables: Mapping[str, pd.DataFrame], title: str) -> Figure:
    """Observed granted share against mean prediction, one line per ``calibration_table``."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 5))
    top = max(float(t[["predicted", "ci_high"]].max().max()) for t in tables.values())
    top = min(1.0, top * 1.08)
    ax.plot([0, top], [0, top], color=eda.AXIS, lw=1, ls="--", label="perfect calibration")
    for (name, t), colour in zip(tables.items(), [eda.BLUE, eda.ORANGE], strict=False):
        yerr = [t["observed"] - t["ci_low"], t["ci_high"] - t["observed"]]
        ax.errorbar(
            t["predicted"],
            t["observed"],
            yerr=yerr,
            marker="o",
            ms=4,
            lw=1.4,
            capsize=2,
            color=colour,
            label=name,
        )
    ax.set(
        xlim=(0, top),
        ylim=(0, top),
        title=title,
        xlabel="mean predicted probability (decile of predictions)",
        ylabel="share of appeals granted",
    )
    ax.grid(axis="x")
    ax.legend(loc="upper left")
    return fig


class Recalibrator:
    """Platt scaling: a logistic regression on the logit of the predicted probability.

    Fitted on the validation data, it corrects a model's predictions for the
    drift of the granted share between training and later years without
    changing their order, so AUC stays the same.
    """

    def __init__(self) -> None:
        self.model = LogisticRegression(alpha=1e-6)  # practically unpenalised

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p: np.ndarray, y: np.ndarray) -> Recalibrator:
        """Learn the correction from predictions ``p`` and labels ``y``."""
        self.model.fit(self._logit(p), np.asarray(y, dtype=int))
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        """Corrected probabilities."""
        return self.model.predict_proba(self._logit(p))[:, 1]


def recalibrate_refit(
    p_valid_before: np.ndarray, y_valid: np.ndarray, p_new_refit: np.ndarray
) -> np.ndarray:
    """Predictions of a model refitted on the validation years, recalibrated as before.

    A model refitted on training plus validation data has seen the validation
    labels, so its correction cannot be learnt there. The correction is learnt
    from the validation predictions ``p_valid_before`` of the same model fitted
    without them, and applied to the refit's predictions ``p_new_refit``.
    """
    return Recalibrator().fit(p_valid_before, y_valid).transform(p_new_refit)


def rule_predictions(train: pd.DataFrame, df: pd.DataFrame, min_n: int = 100) -> np.ndarray:
    """Predictions of the lookup-rule baseline (``eda.baseline_rule``) for the rows of ``df``.

    A row whose combination of subject and WSA ruling was not seen in training
    gets the share of its WSA ruling; a row without a ruling gets the overall
    training share.
    """
    table = eda.baseline_rule(train, min_n=min_n)["prediction"]
    rows = train.dropna(subset=eda.RULE_KEYS)
    by_ruling = rows.groupby("wsa_complaint_dismissed", observed=True)["label"].mean()
    overall = float(train["label"].mean())
    keys = pd.MultiIndex.from_arrays([df[k] for k in eda.RULE_KEYS])
    pred = pd.Series(table.reindex(keys).to_numpy(), index=df.index)
    ruling = df["wsa_complaint_dismissed"].map(by_ruling).astype(float)
    return pred.fillna(ruling).fillna(overall).to_numpy(dtype=float)


def constant_predictions(train: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """The constant baseline: the training granted share for every row."""
    return np.full(len(df), float(train["label"].mean()))

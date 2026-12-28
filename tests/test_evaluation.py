import numpy as np
import pandas as pd
import pytest

from nsa_cassation import evaluation


def test_scores_of_a_perfect_ranking():
    y = np.array([0, 0, 1, 1])
    s = evaluation.scores(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert s["auc"] == 1.0
    assert s["average_precision"] == 1.0
    assert s["brier"] == pytest.approx((0.01 + 0.04 + 0.04 + 0.01) / 4)


def test_weights_act_as_repeated_rows():
    y = np.array([0, 1, 0, 1, 1])
    p = np.array([0.3, 0.6, 0.7, 0.2, 0.9])
    w = np.array([2, 1, 1, 3, 1])
    repeated = evaluation.scores(np.repeat(y, w), np.repeat(p, w))
    assert evaluation.scores(y, p, w) == pytest.approx(repeated)


def test_court_month_joins_court_and_month():
    df = pd.DataFrame(
        {
            "wsa_court": ["A", "A", "B"],
            "wsa_date": pd.to_datetime(["2019-01-03", "2019-01-30", "2019-01-03"]),
        }
    )
    assert list(evaluation.court_month(df)) == ["A|2019-01", "A|2019-01", "B|2019-01"]


def test_bootstrap_resamples_whole_clusters_and_is_reproducible():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    preds = {"a": rng.random(200), "b": rng.random(200)}
    clusters = np.repeat(np.arange(20), 10)
    first = evaluation.bootstrap(y, preds, clusters, n_boot=5, seed=3)
    again = evaluation.bootstrap(y, preds, clusters, n_boot=5, seed=3)
    pd.testing.assert_frame_equal(first, again)
    assert len(first) == 10
    assert set(first["model"]) == {"a", "b"}


def test_compare_gives_paired_differences():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    good = y * 0.5 + rng.random(400) * 0.5
    preds = {"noise": rng.random(400), "good": good}
    table = evaluation.compare(y, preds, np.arange(400) // 10, reference="noise", n_boot=50)
    assert table.loc["noise", "auc_diff"] == 0
    assert table.loc["good", "auc_diff_low"] > 0
    assert table.loc["good", "auc_low"] <= table.loc["good", "auc"] <= table.loc["good", "auc_high"]
    assert table["n"].iloc[0] == 400


def test_by_group_skips_auc_for_one_class_groups():
    y = np.array([0, 1, 0, 0])
    table = evaluation.by_group(y, {"m": np.array([0.1, 0.9, 0.2, 0.3])}, np.array(list("aabb")))
    assert table.loc[("a", "m"), "auc"] == 1.0
    assert np.isnan(table.loc[("b", "m"), "auc"])
    assert table.loc[("b", "m"), "n"] == 2


def test_calibration_table_bins_by_prediction():
    p = np.linspace(0.05, 0.95, 100)
    y = (p > 0.5).astype(int)
    table = evaluation.calibration_table(y, p, bins=4)
    assert len(table) == 4
    assert table["n"].sum() == 100
    assert table["observed"].iloc[0] == 0 and table["observed"].iloc[-1] == 1


def test_recalibrator_keeps_order_and_fixes_the_mean():
    rng = np.random.default_rng(4)
    p = rng.uniform(0.2, 0.6, 2000)
    y = (rng.random(2000) < p / 2).astype(int)  # true rate is half the prediction
    fixed = evaluation.Recalibrator().fit(p, y).transform(p)
    assert np.all(np.diff(fixed[np.argsort(p)]) >= 0)
    assert fixed.mean() == pytest.approx(y.mean(), abs=0.01)


def test_recalibrate_refit_learns_on_the_earlier_fit():
    rng = np.random.default_rng(5)
    p_before = rng.uniform(0.2, 0.6, 2000)
    y = (rng.random(2000) < p_before / 2).astype(int)
    p_refit = rng.uniform(0.2, 0.6, 500)
    expected = evaluation.Recalibrator().fit(p_before, y).transform(p_refit)
    fixed = evaluation.recalibrate_refit(p_before, y, p_refit)
    np.testing.assert_array_equal(fixed, expected)
    assert len(fixed) == len(p_refit)
    assert fixed.mean() < p_refit.mean()  # the earlier fit over-predicted by half


def rule_frame() -> pd.DataFrame:
    rows = (
        [("611", True, 0)] * 90
        + [("611", True, 1)] * 10
        + [("611", False, 1)] * 60
        + [("611", False, 0)] * 40
        + [("601", True, 1)] * 5  # too few rows for its own share
    )
    df = pd.DataFrame(rows, columns=["wsa_case_symbol", "wsa_complaint_dismissed", "label"])
    df["wsa_complaint_dismissed"] = df["wsa_complaint_dismissed"].astype("boolean")
    return df


def test_rule_predictions_use_the_table_and_fall_back():
    train = rule_frame()
    new = pd.DataFrame(
        {
            "wsa_case_symbol": ["611", "611", "601", "999", None],
            "wsa_complaint_dismissed": pd.array([True, False, True, False, pd.NA], "boolean"),
        }
    )
    pred = evaluation.rule_predictions(train, new)
    dismissed_share = 15 / 105
    assert pred == pytest.approx([0.10, 0.60, dismissed_share, 0.60, train["label"].mean()])


def test_constant_predictions():
    train = rule_frame()
    assert set(evaluation.constant_predictions(train, train.head(3))) == {train["label"].mean()}

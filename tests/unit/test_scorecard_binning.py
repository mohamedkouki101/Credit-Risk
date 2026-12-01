"""Step 2.4 (M-03): monotonic WOE binning for the champion scorecard. T-03 and T-07."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk.config import BinningConfig, FeatureSpec, load_all_configs
from credit_risk.models.scorecard import (
    bin_table,
    binning_candidates,
    export_binning,
    fit_binning,
    run_binning,
    woe_transform,
)

CFG: BinningConfig = load_all_configs().scorecard.binning
SPECS = [
    FeatureSpec(name="fico", kind="numeric"),
    FeatureSpec(name="dti", kind="numeric"),
    FeatureSpec(name="noise", kind="numeric"),
    FeatureSpec(name="purpose", kind="categorical"),
]


def _frame(n: int = 20_000, seed: int = 0) -> pd.DataFrame:
    """fico lowers risk, dti raises it, noise does nothing; purpose has a rare level."""
    rng = np.random.default_rng(seed)
    fico = rng.normal(700, 30, n)
    dti = rng.uniform(0, 40, n)
    dti[rng.random(n) < 0.05] = np.nan
    purpose = rng.choice(["credit_card", "debt_consolidation", "car", "other"], n)
    purpose[rng.random(n) < 0.004] = "wedding"  # under 1%: must be grouped (cat_cutoff)
    logit = -1.8 - 0.03 * (fico - 700) + 0.03 * (np.nan_to_num(dti, nan=20.0) - 20)
    logit += np.where(purpose == "car", -0.4, 0.0)
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return pd.DataFrame(
        {"fico": fico, "dti": dti, "noise": rng.normal(size=n), "purpose": purpose, "y": y}
    )


def _fit(df: pd.DataFrame):  # type: ignore[no-untyped-def]
    return fit_binning(df[[s.name for s in SPECS]], df["y"], SPECS, CFG)


# --- conventions ----------------------------------------------------------------------------


def test_woe_sign_higher_woe_means_safer() -> None:
    """WOE = ln(share of goods / share of bads): the lowest-risk bin has the highest WOE."""
    table = bin_table(_fit(_frame()), "fico").query("count > 0")
    assert table.loc[table["event_rate"].idxmin(), "woe"] == table["woe"].max()


def test_missing_values_get_their_own_bin_woe_not_zero() -> None:
    """OptBinning's transform() maps missing to 0 unless metric_missing='empirical'."""
    result = _fit(_frame())
    table = bin_table(result, "dti")
    missing_woe = table.loc[table["bin"] == "Missing", "woe"].item()
    assert missing_woe != 0.0
    row = pd.DataFrame({"fico": [700.0], "dti": [np.nan], "noise": [0.0], "purpose": ["car"]})
    assert woe_transform(result, row)["dti"].item() == pytest.approx(missing_woe)


def test_rare_purpose_is_grouped_not_its_own_bin() -> None:
    table = bin_table(_fit(_frame()), "purpose")
    assert not (table["bin"] == "wedding").any()
    assert table["bin"].str.contains("wedding").any()


# --- T-07: monotone WOE ------------------------------------------------------------------------


def test_t07_selected_numeric_features_have_monotone_woe() -> None:
    result = _fit(_frame())
    for name in result.selected:
        if name == "purpose":
            continue
        woe = bin_table(result, name).query("bin not in ['Special', 'Missing']")["woe"].to_numpy()
        diffs = np.diff(woe)
        assert np.all(diffs <= 1e-12) or np.all(diffs >= -1e-12), name


# --- selection and flags ------------------------------------------------------------------------


def test_iv_selection_keeps_signal_and_drops_noise() -> None:
    result = _fit(_frame())
    assert "fico" in result.selected
    assert "dti" in result.selected
    assert "noise" not in result.selected
    summary = result.summary.set_index("feature")
    assert summary.loc["noise", "iv_train"] < CFG.iv_min


def test_iv_above_leakage_flag_is_flagged_and_above_max_is_not_selected() -> None:
    df = _frame()
    rng = np.random.default_rng(5)
    # strong but not perfect: OptBinning merges pure bins, so a perfect separator would
    # collapse to one bin with IV 0 (the D-05 audit's smoothed IV catches that case)
    df["leaky"] = df["y"] + rng.normal(0, 0.4, len(df))
    specs = [*SPECS, FeatureSpec(name="leaky", kind="numeric")]
    result = fit_binning(df[[s.name for s in specs]], df["y"], specs, CFG)
    row = result.summary.set_index("feature").loc["leaky"]
    assert row["iv_train"] > CFG.iv_max
    assert bool(row["leakage_flag"]) is True
    assert "leaky" not in result.selected


# --- T-03: fitted on train only ---------------------------------------------------------------


def test_t03_perturbing_validation_rows_does_not_move_bin_edges(tmp_path: Path) -> None:
    train, valid = _frame(seed=1), _frame(seed=2)
    a = run_binning(train, valid, SPECS, CFG, out_dir=tmp_path / "a")
    shaken = valid.copy()
    shaken["fico"] = shaken["fico"] * 1.3 + 50
    shaken["y"] = 1 - shaken["y"]
    b = run_binning(train, shaken, SPECS, CFG, out_dir=tmp_path / "b")
    for name in a.selected:
        assert np.array_equal(
            a.process.get_binned_variable(name).splits,
            b.process.get_binned_variable(name).splits,
        ), name


def test_t03_shuffling_train_rows_gives_the_same_bins() -> None:
    train = _frame(seed=1)
    a = _fit(train)
    b = _fit(train.sample(frac=1.0, random_state=7).reset_index(drop=True))
    for name in a.selected:
        assert np.allclose(
            a.process.get_binned_variable(name).splits,
            b.process.get_binned_variable(name).splits,
        ), name


def test_validation_iv_is_reported_with_frozen_train_bins(tmp_path: Path) -> None:
    result = run_binning(_frame(seed=1), _frame(seed=2), SPECS, CFG, out_dir=tmp_path)
    s = result.summary.set_index("feature")
    assert s.loc["fico", "iv_valid"] == pytest.approx(s.loc["fico", "iv_train"], rel=0.25)


# --- candidates and export ---------------------------------------------------------------


def test_candidates_are_the_whitelist_minus_audit_drops() -> None:
    features = load_all_configs().features
    audit = pd.DataFrame(
        {
            "feature": features.feature_names(),
            "decision": [
                "drop" if f in {"term", "application_type"} else "keep"
                for f in features.feature_names()
            ],
        }
    )
    names = [s.name for s in binning_candidates(features, audit)]
    assert "term" not in names and "application_type" not in names
    assert len(names) == len(features.feature_names()) - 2


def test_export_writes_a_table_per_feature_and_a_summary(tmp_path: Path) -> None:
    result = run_binning(_frame(seed=1), _frame(seed=2), SPECS, CFG, out_dir=tmp_path)
    paths = export_binning(result, tmp_path)
    names = {p.name for p in paths}
    assert names == {"fico.csv", "dti.csv", "noise.csv", "purpose.csv", "iv_summary.csv"}
    summary = pd.read_csv(tmp_path / "iv_summary.csv")
    assert {"feature", "kind", "iv_train", "iv_valid", "n_bins", "selected", "leakage_flag"} <= set(
        summary.columns
    )

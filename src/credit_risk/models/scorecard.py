"""Champion scorecard (M2): monotonic WOE binning (M-03), then WOE logistic regression (M-04)
and PDO points (M-05).

Binning (this step):

- One OptBinning ``BinningProcess`` over the candidate features, **fitted on train only**
  (leakage check L3, test T-03). Validation rows are only transformed with the frozen bins.
- Numeric and ordinal features: ``monotonic_trend`` from ``configs/scorecard.yaml``
  (``auto_asc_desc``: the solver picks increasing or decreasing), so WOE moves one way
  across bins (T-07). Categorical features are ordered by bad rate by OptBinning;
  ``purpose`` levels under 1% of train are grouped (data plan 5.2).
- ``min_bin_size`` 5%; missing values form their own bin; features are selected when
  train IV is in [``iv_min``, ``iv_max``]. IV above ``iv_leakage_flag`` (0.5) is flagged
  for a leakage check (R2, heuristic).
- Gotcha: OptBinning merges *pure* bins (no goods or no bads), so a feature that
  separates the target perfectly collapses to one bin with IV 0 and is dropped as
  uninformative instead of flagged. The D-05 audit (``data/audit.py``) computes IV with
  0.5-count smoothing and flags that case before binning ever sees it.

Sign convention (OptBinning): ``WOE = ln(share of goods / share of bads)`` in a bin, so
**higher WOE = safer**, consistent with odds quoted as good:bad in the PDO scaling.
``woe_transform`` passes ``metric_missing="empirical"``: OptBinning's default would map
missing values to WOE 0 instead of the missing bin's own WOE.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from optbinning import BinningProcess

from credit_risk.config import (
    REPO_ROOT,
    BinningConfig,
    FeaturesConfig,
    FeatureSpec,
    load_all_configs,
    load_base_config,
)
from credit_risk.data.features import model_frame

CAT_CUTOFF = {"purpose": 0.01}  # data plan 5.2: purpose levels under 1% -> grouped
SPECIAL_BINS = ("Special", "Missing")


@dataclass(frozen=True)
class BinningResult:
    process: BinningProcess
    specs: tuple[FeatureSpec, ...]
    selected: list[str]
    summary: pd.DataFrame  # feature, kind, iv_train, iv_valid, n_bins, selected, leakage_flag


def binning_candidates(features: FeaturesConfig, audit: pd.DataFrame) -> list[FeatureSpec]:
    """Whitelisted features the D-05 audit kept, in whitelist order."""
    keep = set(audit.loc[audit["decision"] == "keep", "feature"])
    return [spec for spec in features.features if spec.name in keep]


def fit_binning(
    x_train: pd.DataFrame, y_train: pd.Series, specs: Sequence[FeatureSpec], cfg: BinningConfig
) -> BinningResult:
    """Fit the binning process on train rows only."""
    names = [s.name for s in specs]
    categorical = [s.name for s in specs if s.kind == "categorical"]
    fit_params: dict[str, dict[str, object]] = {}
    for spec in specs:
        if spec.kind == "categorical":
            if spec.name in CAT_CUTOFF:
                fit_params[spec.name] = {"cat_cutoff": CAT_CUTOFF[spec.name]}
        else:
            fit_params[spec.name] = {"monotonic_trend": cfg.monotonic_trend}
    process = BinningProcess(
        variable_names=names,
        categorical_variables=categorical,
        min_bin_size=cfg.min_bin_size,
        selection_criteria={"iv": {"min": cfg.iv_min, "max": cfg.iv_max}},
        binning_fit_params=fit_params,
    )
    x = x_train[names].copy()
    for name in categorical:
        x[name] = x[name].astype(object)
    process.fit(x, np.asarray(y_train, dtype=np.int_))

    raw = process.summary().set_index("name")
    summary = pd.DataFrame(
        {
            "feature": names,
            "kind": [s.kind for s in specs],
            "iv_train": [float(raw.loc[n, "iv"]) for n in names],
            "iv_valid": np.nan,
            "n_bins": [int(raw.loc[n, "n_bins"]) for n in names],
            "selected": [bool(raw.loc[n, "selected"]) for n in names],
        }
    )
    summary["leakage_flag"] = summary["iv_train"] > cfg.iv_leakage_flag
    selected = summary.loc[summary["selected"], "feature"].tolist()
    return BinningResult(process, tuple(specs), selected, summary)


def _bin_label(value: object) -> str:
    if isinstance(value, np.ndarray | list | tuple):
        return " | ".join(str(v) for v in value)
    return str(value)


def bin_table(result: BinningResult, name: str) -> pd.DataFrame:
    """Bins of one feature: ``bin``, ``count``, ``n_good``, ``n_bad``, ``event_rate``, ``woe``,
    ``iv``. ``event_rate`` is the bad rate; ``woe`` = ln(goods share / bads share)."""
    raw = result.process.get_binned_variable(name).binning_table.build()
    raw = raw.drop(index="Totals")
    return pd.DataFrame(
        {
            "bin": [_bin_label(b) for b in raw["Bin"]],
            "count": raw["Count"].astype(int).to_numpy(),
            "n_good": raw["Non-event"].astype(int).to_numpy(),
            "n_bad": raw["Event"].astype(int).to_numpy(),
            "event_rate": raw["Event rate"].astype(float).to_numpy(),
            "woe": raw["WoE"].astype(float).to_numpy(),
            "iv": raw["IV"].astype(float).to_numpy(),
        }
    )


def woe_transform(result: BinningResult, x: pd.DataFrame) -> pd.DataFrame:
    """WOE of each selected feature; missing and special values get their own bin's WOE."""
    names = [s.name for s in result.specs]
    out = result.process.transform(
        x[names], metric="woe", metric_missing="empirical", metric_special="empirical"
    )
    return pd.DataFrame(out, columns=result.selected, index=x.index)


def _iv_with_frozen_bins(result: BinningResult, name: str, x: pd.Series, y: pd.Series) -> float:
    """IV of ``x`` on new rows, using the train bins (empty cells count as 0.5 loans)."""
    optb = result.process.get_binned_variable(name)
    labels = pd.Series(optb.transform(x.to_numpy(), metric="bins"), index=x.index).map(_bin_label)
    yv = np.asarray(y, dtype=np.int_)
    counts = pd.crosstab(labels, yv).reindex(columns=[0, 1], fill_value=0)
    good = np.where(counts[0] == 0, 0.5, counts[0]) / max(counts[0].sum(), 1)
    bad = np.where(counts[1] == 0, 0.5, counts[1]) / max(counts[1].sum(), 1)
    return float(np.sum((good - bad) * np.log(good / bad)))


def run_binning(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    specs: Sequence[FeatureSpec],
    cfg: BinningConfig,
    out_dir: Path,
) -> BinningResult:
    """Fit on ``train``, add validation IV with the frozen bins, export the tables."""
    names = [s.name for s in specs]
    result = fit_binning(train[names], train["y"], specs, cfg)
    iv_valid = [
        _iv_with_frozen_bins(
            result, n, valid[n].astype(object) if s.kind == "categorical" else valid[n], valid["y"]
        )
        for n, s in zip(names, specs, strict=True)
    ]
    result = replace(result, summary=result.summary.assign(iv_valid=iv_valid))
    export_binning(result, out_dir)
    return result


def export_binning(result: BinningResult, out_dir: Path) -> list[Path]:
    """``<feature>.csv`` per candidate plus ``iv_summary.csv``; returns the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for spec in result.specs:
        path = out_dir / f"{spec.name}.csv"
        bin_table(result, spec.name).to_csv(path, index=False, lineterminator="\n")
        paths.append(path)
    summary_path = out_dir / "iv_summary.csv"
    result.summary.to_csv(summary_path, index=False, lineterminator="\n")
    paths.append(summary_path)
    return paths


def main() -> None:
    """Fit the binning on the real train split and export ``reports/binning/``."""
    cfg = load_all_configs()
    base = load_base_config()
    processed = REPO_ROOT / base.paths.data_processed
    train = pd.read_parquet(processed / "train.parquet")
    valid = pd.read_parquet(processed / "valid.parquet")
    audit = pd.read_csv(REPO_ROOT / base.paths.results / "feature_audit.csv")
    specs = binning_candidates(cfg.features, audit)
    x_train = model_frame(train, cfg.features).assign(y=train["y"])
    x_valid = model_frame(valid, cfg.features).assign(y=valid["y"])
    result = run_binning(
        x_train, x_valid, specs, cfg.scorecard.binning, REPO_ROOT / base.paths.reports / "binning"
    )
    print(result.summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

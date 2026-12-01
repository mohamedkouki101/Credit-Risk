"""Naive (M0) and incumbent (M1) baselines (M-01). Every later model must beat these.

- **M0 naive:** predicts the train bad rate for every loan. AUC is exactly 0.5 and its
  Brier score, rate x (1 - rate), is the floor a useful PD has to beat.
- **M1 incumbent:** Lending Club's own ``sub_grade`` (A1 safest ... G5 riskiest) as an
  ordinal score 1-35, higher = riskier. Its PD is the train bad rate of the sub-grade.
  ``sub_grade`` is an output of LC's risk model, so M1 is a **benchmark only**: it is
  never a feature (T-01). LC may have used information that is not in the public file,
  so M1 bounds what the public fields can reach (criterion C8: reported either way).

``run_baselines`` fits on train, scores validation only and logs both runs.
The OOT test set is never read here.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from credit_risk import provenance
from credit_risk.evaluation.evaluate import metric_set
from credit_risk.log import ExperimentRecord, append_experiment

SUB_GRADES = [f"{grade}{step}" for grade in "ABCDEFG" for step in range(1, 6)]
SUB_GRADE_RANK = {g: float(i) for i, g in enumerate(SUB_GRADES, start=1)}


def sub_grade_ordinal(sub_grade: pd.Series) -> pd.Series:
    """A1 -> 1 ... G5 -> 35. Raises ``ValueError`` on a missing or unknown value."""
    ranks = sub_grade.map(SUB_GRADE_RANK)
    bad = sub_grade[ranks.isna()]
    if len(bad):
        raise ValueError(f"unknown or missing sub_grade value(s): {sorted(map(str, set(bad)))}")
    return ranks.astype("float64")


class NaiveModel:
    """M0: the train bad rate for everyone."""

    rate_: float

    def fit(self, y: pd.Series) -> Self:
        self.rate_ = float(np.asarray(y, dtype=np.float64).mean())
        return self

    def predict_proba(self, x: pd.DataFrame) -> NDArray[np.float64]:
        """P(bad) for each row of ``x`` (the same value for all)."""
        return np.full(len(x), self.rate_, dtype=np.float64)


class IncumbentModel:
    """M1: LC ``sub_grade`` as a score; PD = train bad rate of that sub-grade."""

    rate_by_grade_: dict[str, float]
    overall_rate_: float

    def fit(self, train: pd.DataFrame) -> Self:
        sub_grade_ordinal(train["sub_grade"])  # validates the values
        y = train["y"].astype("float64")
        self.overall_rate_ = float(y.mean())
        self.rate_by_grade_ = y.groupby(train["sub_grade"]).mean().to_dict()
        return self

    def score(self, x: pd.DataFrame) -> NDArray[np.float64]:
        """Ordinal 1-35, higher = riskier (the project's score orientation)."""
        return np.asarray(sub_grade_ordinal(x["sub_grade"]), dtype=np.float64)

    def predict_proba(self, x: pd.DataFrame) -> NDArray[np.float64]:
        """Train bad rate of each row's sub-grade; unseen sub-grades get the overall rate."""
        sub_grade_ordinal(x["sub_grade"])
        rates = x["sub_grade"].map(self.rate_by_grade_).fillna(self.overall_rate_)
        return np.asarray(rates, dtype=np.float64)


def run_baselines(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    log_path: Path,
    n_boot: int = 2_000,
    seed: int = 42,
    git_sha: str | None = None,
) -> pd.DataFrame:
    """Fit M0 and M1 on ``train``, evaluate on ``valid``, append both runs to ``log_path``.

    Returns one summary row per model (metrics on validation).
    """
    sha = git_sha or provenance.git_sha()
    y_valid = valid["y"].astype("float64")
    cfg_hash, dat_hash = provenance.config_hash(), provenance.data_hash()
    bad_rate_eval = float(y_valid.mean())
    rows = []
    for name in ("M0", "M1"):
        start = time.perf_counter()
        if name == "M0":
            m0 = NaiveModel().fit(train["y"])
            p = m0.predict_proba(valid)
            score, notes = p, "constant train bad rate"
            params: dict[str, object] = {"train_bad_rate": m0.rate_}
        else:
            m1 = IncumbentModel().fit(train)
            score, p = m1.score(valid), m1.predict_proba(valid)
            params = {"score": "sub_grade ordinal 1-35", "pd": "train bad rate per sub_grade"}
            notes = "LC incumbent benchmark; never a feature"
        metrics = metric_set(y_valid, score, p, n_boot=n_boot, seed=seed)
        record = ExperimentRecord(
            run_id=provenance.run_id(name, "baseline"),
            model=name,
            params=params,
            metrics=metrics,
            duration_s=time.perf_counter() - start,
            notes=notes,
            git_sha=sha,
            config_hash=cfg_hash,
            data_hash=dat_hash,
            stage="validation",
            seed=seed,
            n_train=len(train),
            n_eval=len(valid),
            bad_rate_eval=bad_rate_eval,
            prereg_tag=provenance.PREREG_TAG,
        )
        append_experiment(record, log_path)
        flat = metrics.model_dump(exclude={"auc_ci"})
        low, high = metrics.auc_ci or (None, None)
        rows.append({"model": name, **flat, "auc_ci_low": low, "auc_ci_high": high})
    return pd.DataFrame(rows)

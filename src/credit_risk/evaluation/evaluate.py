"""One call that computes the logged metric set for a model on one evaluation set.

``score`` ranks (higher = more likely bad) and feeds AUC, Gini, KS and PR-AUC; ``p`` is the
PD and feeds Brier, log-loss and the calibration slope/intercept. For a model whose score
is its PD, pass the same array twice. The AUC CI is a percentile bootstrap.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from credit_risk.evaluation.metrics import (
    auc,
    bootstrap_ci,
    brier,
    calibration_slope_intercept,
    ks,
    log_loss,
    pr_auc,
)
from credit_risk.log import Metrics


def metric_set(
    y: ArrayLike, score: ArrayLike, p: ArrayLike, n_boot: int = 2_000, seed: int = 42
) -> Metrics:
    """AUC (with 95% bootstrap CI), Gini, KS, PR-AUC, Brier, log-loss, calibration."""
    yv = np.asarray(y, dtype=np.float64)
    sv = np.asarray(score, dtype=np.float64)
    pv = np.asarray(p, dtype=np.float64)
    point, low, high = bootstrap_ci(yv, sv, auc, n_resamples=n_boot, seed=seed)
    constant_p = bool(np.all(pv == pv[0]))
    slope, intercept = (None, None) if constant_p else calibration_slope_intercept(yv, pv)
    return Metrics(
        auc=point,
        auc_ci=(low, high),
        gini=2 * point - 1,
        ks=ks(yv, sv),
        pr_auc=pr_auc(yv, sv),
        brier=brier(yv, pv),
        log_loss=log_loss(yv, pv),
        cal_slope=slope,
        cal_intercept=intercept,
    )

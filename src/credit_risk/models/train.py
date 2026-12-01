"""The ``train`` stage: fit models on train, evaluate on validation, log every run.

Reads ``data/processed/train.parquet`` and ``valid.parquet`` only. The OOT test set is
read solely by the ``final`` stage (PLAN §8, L5). So far this runs the baselines (M-01);
the scorecard and LightGBM are added in later steps.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from credit_risk.config import REPO_ROOT, load_base_config
from credit_risk.models.baselines import run_baselines


def run_train_stage(
    processed_dir: Path | None = None,
    results_dir: Path | None = None,
    n_boot: int = 2_000,
) -> Path:
    """Run the baselines and write ``results/baselines_validation.csv``; return its path."""
    base = load_base_config()
    processed_dir = processed_dir or REPO_ROOT / base.paths.data_processed
    results_dir = results_dir or REPO_ROOT / base.paths.results
    results_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(processed_dir / "train.parquet")
    valid = pd.read_parquet(processed_dir / "valid.parquet")
    summary = run_baselines(
        train,
        valid,
        log_path=results_dir / "experiments.jsonl",
        n_boot=n_boot,
        seed=base.global_seed,
    )
    out = results_dir / "baselines_validation.csv"
    summary.to_csv(out, index=False, lineterminator="\n")
    return out

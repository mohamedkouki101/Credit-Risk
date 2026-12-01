"""Step 2.2 (M-01): naive (M0) and incumbent (M1) baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk.evaluation.evaluate import metric_set
from credit_risk.evaluation.metrics import auc, brier
from credit_risk.log import read_experiments
from credit_risk.models.baselines import (
    IncumbentModel,
    NaiveModel,
    run_baselines,
    sub_grade_ordinal,
)


def _frame(n: int = 2_000, seed: int = 0) -> pd.DataFrame:
    """Loans whose bad rate rises with sub-grade, like the real file."""
    rng = np.random.default_rng(seed)
    grades = [f"{g}{i}" for g in "ABCDEFG" for i in range(1, 6)]
    sub = rng.choice(grades, size=n)
    risk = np.array([grades.index(s) for s in sub]) / 34
    y = rng.binomial(1, 0.05 + 0.4 * risk)
    return pd.DataFrame({"sub_grade": sub, "y": pd.array(y, dtype="Int8"), "loan_amnt": 1000.0})


# --- M0 ----------------------------------------------------------------------------------------


def test_m0_auc_is_exactly_one_half() -> None:
    """Acceptance test of M-01: a constant score cannot rank."""
    train, valid = _frame(seed=1), _frame(seed=2)
    m0 = NaiveModel().fit(train["y"])
    assert auc(valid["y"], m0.predict_proba(valid)) == 0.5


def test_m0_predicts_the_train_bad_rate_for_everyone() -> None:
    train, valid = _frame(seed=1), _frame(seed=2)
    m0 = NaiveModel().fit(train["y"])
    p = m0.predict_proba(valid)
    assert np.all(p == pytest.approx(train["y"].mean()))
    assert len(p) == len(valid)


def test_m0_brier_is_the_floor_rate_times_one_minus_rate() -> None:
    train = _frame(seed=1)
    m0 = NaiveModel().fit(train["y"])
    rate = train["y"].mean()
    assert brier(train["y"], m0.predict_proba(train)) == pytest.approx(rate * (1 - rate))


# --- M1 ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("grade", "rank"), [("A1", 1), ("A5", 5), ("B1", 6), ("C3", 13), ("G5", 35)]
)
def test_sub_grade_ordinal(grade: str, rank: int) -> None:
    assert sub_grade_ordinal(pd.Series([grade])).iloc[0] == rank


@pytest.mark.parametrize("bad", ["H1", "A6", "a1", None])
def test_sub_grade_ordinal_rejects_unknown_or_missing(bad: str | None) -> None:
    with pytest.raises(ValueError, match="sub_grade"):
        sub_grade_ordinal(pd.Series(["A1", bad]))


def test_m1_score_is_higher_for_riskier_grades() -> None:
    m1 = IncumbentModel().fit(_frame(seed=1))
    score = m1.score(pd.DataFrame({"sub_grade": ["A1", "D2", "G5"]}))
    assert list(score) == [1.0, 17.0, 35.0]


def test_m1_pd_is_the_train_bad_rate_per_sub_grade() -> None:
    train = _frame(seed=1)
    m1 = IncumbentModel().fit(train)
    expected = train.groupby("sub_grade")["y"].mean()
    out = m1.predict_proba(pd.DataFrame({"sub_grade": ["A1", "G5"]}))
    assert out == pytest.approx([expected["A1"], expected["G5"]])


def test_m1_unseen_grade_gets_the_overall_train_rate() -> None:
    train = _frame(seed=1)
    train = train[train["sub_grade"] != "G5"]
    m1 = IncumbentModel().fit(train)
    assert m1.predict_proba(pd.DataFrame({"sub_grade": ["G5"]}))[0] == pytest.approx(
        train["y"].mean()
    )


def test_m1_ranks_much_better_than_chance() -> None:
    train, valid = _frame(seed=1), _frame(seed=2)
    m1 = IncumbentModel().fit(train)
    assert auc(valid["y"], m1.score(valid)) > 0.65


# --- metric set and logging -----------------------------------------------------------------


def test_metric_set_has_point_estimates_and_an_auc_ci() -> None:
    valid = _frame(seed=2)
    m1 = IncumbentModel().fit(_frame(seed=1))
    m = metric_set(valid["y"], m1.score(valid), m1.predict_proba(valid), n_boot=100, seed=42)
    assert m.auc == pytest.approx(auc(valid["y"], m1.score(valid)))
    assert m.gini == pytest.approx(2 * m.auc - 1)
    assert m.auc_ci is not None and m.auc_ci[0] < m.auc < m.auc_ci[1]
    assert m.brier is not None and m.log_loss is not None and m.ks is not None


def test_run_baselines_logs_m0_and_m1_on_validation(tmp_path: Path) -> None:
    log = tmp_path / "experiments.jsonl"
    summary = run_baselines(
        _frame(seed=1), _frame(seed=2), log_path=log, n_boot=50, seed=42, git_sha="abc1234"
    )
    records = read_experiments(log)
    assert [r.model for r in records] == ["M0", "M1"]
    assert {r.stage for r in records} == {"validation"}
    assert all(r.prereg_tag == "prereg-v1" for r in records)
    assert records[0].metrics.auc == 0.5
    assert records[1].metrics.auc_ci is not None
    assert records[0].n_eval == records[1].n_eval == 2_000
    assert list(summary["model"]) == ["M0", "M1"]


def test_train_stage_reads_only_train_and_valid(tmp_path: Path) -> None:
    """No test.parquet exists here: the stage must not need the OOT set."""
    from credit_risk.models.train import run_train_stage

    processed, results = tmp_path / "processed", tmp_path / "results"
    processed.mkdir()
    _frame(seed=1).to_parquet(processed / "train.parquet", index=False)
    _frame(seed=2).to_parquet(processed / "valid.parquet", index=False)
    out = run_train_stage(processed_dir=processed, results_dir=results, n_boot=50)
    table = pd.read_csv(out)
    assert list(table["model"]) == ["M0", "M1"]
    assert table.loc[0, "auc"] == 0.5
    assert "auc_ci" not in table.columns
    assert table.loc[1, "auc_ci_low"] < table.loc[1, "auc"] < table.loc[1, "auc_ci_high"]
    assert len(read_experiments(results / "experiments.jsonl")) == 2


def test_train_stage_is_wired_into_the_cli() -> None:
    from credit_risk.__main__ import STAGES

    assert STAGES["train"].__name__ == "run_train_cli"

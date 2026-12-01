"""Step 2.3 (M-02): reproduce Sanz-Guerrero & Arroyo's baseline AUC on the Zenodo extract."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk.log import read_experiments
from credit_risk.models.reproduction import (
    PAPER_AUC,
    cross_validated_auc,
    prepare_zenodo,
    run_reproduction,
    verdict,
)

COLUMNS = [
    "id", "issue_d", "revenue", "dti_n", "loan_amnt", "fico_n", "experience_c", "emp_length",
    "purpose", "home_ownership_n", "addr_state", "zip_code", "Default", "title", "desc",
]  # fmt: skip


def _zenodo(n: int = 3_000, seed: int = 0) -> pd.DataFrame:
    """Zenodo-shaped rows; default risk falls with FICO, about half the rows have a desc."""
    rng = np.random.default_rng(seed)
    fico = rng.normal(700, 30, n)
    p = 1 / (1 + np.exp(-(-1.7 - 0.03 * (fico - 700))))
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "issue_d": "Mar-2012",
            "revenue": rng.lognormal(11, 0.5, n),
            "dti_n": rng.uniform(0, 35, n),
            "loan_amnt": rng.integers(1_000, 35_000, n),
            "fico_n": fico,
            "experience_c": 1,
            "emp_length": rng.choice(["< 1 year", "5 years", "10+ years", None], n),
            "purpose": rng.choice(["credit_card", "debt_consolidation", "other"], n),
            "home_ownership_n": rng.choice(["RENT", "MORTGAGE", "OWN", "ANY", "NONE"], n),
            "addr_state": rng.choice(["CA", "NY", "TX"], n),
            "zip_code": "940xx",
            "Default": rng.binomial(1, p),
            "title": "Debt consolidation",
            "desc": rng.choice(["Borrower added on 03/01/12 > pay off cards", None, "  "], n),
        }
    )[COLUMNS]


def test_prepare_keeps_only_loans_with_a_description() -> None:
    df = _zenodo()
    x, y = prepare_zenodo(df, desc_only=True)
    has_desc = df["desc"].fillna("").str.strip().ne("")
    assert len(x) == len(y) == int(has_desc.sum())
    x_all, _ = prepare_zenodo(df, desc_only=False)
    assert len(x_all) == len(df)


def test_prepare_uses_only_the_papers_eight_inputs() -> None:
    x, y = prepare_zenodo(_zenodo(), desc_only=False)
    sources = {c.split("__")[0] for c in x.columns}
    assert sources == {
        "revenue", "dti_n", "loan_amnt", "fico_n",
        "emp_length", "purpose", "home_ownership_n", "addr_state",
    }  # fmt: skip
    for leaked in ("Default", "desc", "title", "zip_code", "id", "issue_d", "experience_c"):
        assert not any(c.startswith(leaked) for c in x.columns), leaked
    assert set(np.unique(y)) <= {0, 1}


def test_prepare_encoding_follows_the_paper() -> None:
    x, _ = prepare_zenodo(_zenodo(), desc_only=False)
    assert "emp_length__NI" in x.columns  # missing employment length = "no information"
    assert "home_ownership_n__OTHER" in x.columns  # ANY / NONE merged into OTHER
    assert not any(c in x.columns for c in ("home_ownership_n__ANY", "home_ownership_n__NONE"))


def test_cv_is_stratified_seeded_and_finds_the_signal() -> None:
    x, y = prepare_zenodo(_zenodo(n=4_000), desc_only=False)
    a = cross_validated_auc(x, y, n_splits=5, seed=42)
    b = cross_validated_auc(x, y, n_splits=5, seed=42)
    assert len(a.fold_aucs) == 5
    assert a.fold_aucs == b.fold_aucs
    assert a.mean_auc > 0.6
    assert abs(a.pooled_auc - a.mean_auc) < 0.03
    assert max(abs(r - y.mean()) for r in a.fold_bad_rates) < 0.01


@pytest.mark.parametrize(
    ("auc", "expected"),
    [(PAPER_AUC, "reproduced"), (PAPER_AUC + 0.0099, "reproduced"), (PAPER_AUC - 0.02, "gap")],
)
def test_verdict(auc: float, expected: str) -> None:
    assert verdict(auc) == expected


def test_run_reproduction_writes_results_report_and_log(tmp_path: Path) -> None:
    raw = tmp_path / "zenodo.csv"
    _zenodo(n=4_000).to_csv(raw, index=False)
    out = run_reproduction(
        raw,
        results_dir=tmp_path / "results",
        research_dir=tmp_path / "research",
        n_splits=3,
        git_sha="abc1234",
    )
    table = pd.read_csv(out.results_csv)
    assert list(table["rows"]) == ["desc_only", "all_rows"]
    assert {"mean_auc", "pooled_auc", "n", "bad_rate", "verdict"} <= set(table.columns)
    assert table.loc[1, "verdict"] == "not in paper"  # the paper only used desc_only rows
    md = out.report_md.read_text(encoding="utf-8")
    assert "0.6575" in md and "Sanz-Guerrero" in md
    records = read_experiments(tmp_path / "results" / "experiments.jsonl")
    assert [r.ablation for r in records] == ["M-02-desc_only", "M-02-all_rows"]
    assert all(r.data_hash.startswith("sha256:") for r in records)

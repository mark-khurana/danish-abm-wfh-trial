"""Quick checks: the published numbers, the randomization, and a small run of the demo."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "figures" / "data"


@pytest.mark.parametrize("effect, group, expected", [
    ("direct", "eligible workers", (6.1, 4.9, 7.5)),
    ("indirect", "eligible workers", (4.8, 3.1, 6.6)),
    ("indirect", "not eligible 0-19", (1.6, 1.2, 2.3)),
    ("indirect", "not eligible 20-69", (2.7, 1.9, 3.8)),
    ("indirect", "not eligible 70+", (0.9, 0.6, 1.3)),
])
def test_published_effects(effect, group, expected):
    d = pd.read_csv(DATA / "effects.csv")
    row = d[(d.effect == effect) & (d.group == group) & (d.coverage == 50) & (d.estimand == "effect")]
    assert tuple(row[["averted", "lower", "upper"]].iloc[0].round(1)) == expected


def test_total_is_direct_plus_indirect():
    d = pd.read_csv(DATA / "effects.csv")
    d = d[(d.group == "eligible workers") & (d.estimand == "effect")]
    d = d.pivot(index="coverage", columns="effect", values="averted")
    assert np.allclose(d.total, d.direct + d.indirect, atol=0.3)


def test_occupations_and_municipalities():
    strata = pd.read_csv(ROOT / "wfh_trial/data/municipality_strata_2020Q4.csv")
    occupations = pd.read_csv(ROOT / "wfh_trial/data/eligible_occupations_4digit.csv")
    assert len(strata) == 98 and strata.municipality_code.is_unique
    assert 0 < occupations.eligible.mean() < 1


def test_demo_runs(tmp_path):
    done = subprocess.run([sys.executable, "examples/run_demo.py", "--n", "20000", "--draws", "2"],
                          cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    table = pd.read_csv(ROOT / "demo_output" / "effects.csv", index_col="effect")
    assert list(table.index) == ["direct", "indirect", "total", "overall"]
    assert np.isfinite(table.to_numpy()).all()
    totals = pd.read_csv(ROOT / "demo_output" / "runs" / "run_totals_000.csv").groupby("arm").infections.sum()
    assert totals["trial_50"] < totals["baseline"]

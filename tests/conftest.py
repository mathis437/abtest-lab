import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def synthetic(n=80000, treat_share=0.9, p_control=0.02, lift=0.006, seed=0):
    rng = np.random.default_rng(seed)
    arm = np.where(rng.random(n) < treat_share, "ad", "psa")
    p = np.where(arm == "ad", p_control + lift, p_control)
    return pd.DataFrame({
        "user_id": np.arange(1000, 1000 + n), "test_group": arm, "converted": (rng.random(n) < p).astype(int),
        "total_ads": rng.integers(1, 60, n), "most_ads_day": rng.choice(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], n),
        "most_ads_hour": rng.integers(0, 24, n)})


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Scratch repo layout so locks, logs and reports never touch the real ones."""
    (tmp_path / "data").mkdir()
    shutil.copy(ROOT / "data" / "UPSTREAM.json", tmp_path / "data" / "UPSTREAM.json")
    shutil.copy(ROOT / "plan.json", tmp_path / "plan.json")
    monkeypatch.chdir(tmp_path)
    return tmp_path
